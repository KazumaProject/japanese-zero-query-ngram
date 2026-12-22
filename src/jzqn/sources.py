"""Zero-disk-cache HTTP Range & stream readers for pinned Hugging Face datasets.

Never writes to `~/.cache/huggingface` or temporary disk files:
- Parquet files are streamed row-group by row-group via pure HTTP `Range` requests
  backed by a bounded in-memory LRU block cache (default 8 x 2 MiB = 16 MiB RAM).
- JSONL / `.jsonl.gz` files are streamed line-by-line over HTTP.
"""

from __future__ import annotations

import gzip
import io
import json
import os
import urllib.error
import urllib.request
from collections import OrderedDict
from collections.abc import Iterator
from dataclasses import dataclass

import pyarrow.parquet as pq

from jzqn.normalize import (
    BenchmarkLeakFilter,
    clean_wikipedia_article,
    is_modern_aozora_record,
    split_and_filter_sentences,
    strip_real_persona_chat_prompt,
)

# Domain bitmasks
DOMAIN_FINEWEB2 = 0
DOMAIN_CHAT_PERSONA = 1
DOMAIN_WIKIMEDIA = 2
DOMAIN_ARENA_USER = 3
DOMAIN_AOZORA_MODERN = 4
NUM_CORPUS_DOMAINS = 5

DOMAIN_NAMES: tuple[str, ...] = (
    "fineweb2",
    "chat_persona",
    "wikimedia",
    "arena_user",
    "aozora_modern",
)

# Bitmask of domains allowed in the ShareAlike-free `permissive` track
PERMISSIVE_DOMAIN_MASK: int = (
    (1 << DOMAIN_FINEWEB2) | (1 << DOMAIN_ARENA_USER) | (1 << DOMAIN_AOZORA_MODERN)
)
FULL_DOMAIN_MASK: int = (1 << NUM_CORPUS_DOMAINS) - 1


@dataclass(frozen=True)
class PinnedDatasetSpec:
    key: str
    domain_id: int
    repo_id: str
    revision: str
    license_id: str
    permissive_compatible: bool
    files: tuple[str, ...]


PINNED_SOURCES: dict[str, PinnedDatasetSpec] = {
    "fineweb2": PinnedDatasetSpec(
        key="fineweb2",
        domain_id=DOMAIN_FINEWEB2,
        repo_id="HuggingFaceFW/fineweb-2",
        revision="af9c13333eb981300149d5ca60a8e9d659b276b9",
        license_id="ODC-By-1.0",
        permissive_compatible=True,
        files=(
            "data/jpn_Jpan/train/000_00000.parquet",
            "data/jpn_Jpan/train/000_00001.parquet",
        ),
    ),
    "chat_persona": PinnedDatasetSpec(
        key="chat_persona",
        domain_id=DOMAIN_CHAT_PERSONA,
        repo_id="JINIAC/real-persona-chat",
        revision="c285b5064f90166c2843ec56a63b58d42bd2f538",
        license_id="CC-BY-SA-4.0",
        permissive_compatible=False,
        files=("data/train-00000-of-00001.parquet",),
    ),
    "wikimedia": PinnedDatasetSpec(
        key="wikimedia",
        domain_id=DOMAIN_WIKIMEDIA,
        repo_id="wikimedia/wikipedia",
        revision="b04c8d1ceb2f5cd4588862100d08de323dccfbaa",
        license_id="CC-BY-SA-3.0/4.0",
        permissive_compatible=False,
        files=(
            "20231101.ja/train-00000-of-00015.parquet",
            "20231101.ja/train-00001-of-00015.parquet",
        ),
    ),
    "arena_user": PinnedDatasetSpec(
        key="arena_user",
        domain_id=DOMAIN_ARENA_USER,
        repo_id="llm-jp/llm-jp-chatbot-arena-conversations",
        revision="92864ad27782ab4675593e702b6a845880bd5ae1",
        license_id="CC-BY-4.0 (user prompts only)",
        permissive_compatible=True,
        files=(
            "250129-250211/conversations.jsonl",
            "250616-260308/conversations.jsonl",
        ),
    ),
    "aozora_modern": PinnedDatasetSpec(
        key="aozora_modern",
        domain_id=DOMAIN_AOZORA_MODERN,
        repo_id="globis-university/aozorabunko-clean",
        revision="42a9c9c0f1d67e6a5554d9bea4201973dc9b049c",
        license_id="CC-BY-4.0",
        permissive_compatible=True,
        files=("aozorabunko-dedupe-clean.jsonl.gz",),
    ),
}


def build_hf_resolve_url(repo_id: str, revision: str, rel_path: str) -> str:
    """Build direct immutable Hugging Face dataset resolve URL."""
    return f"https://huggingface.co/datasets/{repo_id}/resolve/{revision}/{rel_path}"


def _auth_headers() -> dict[str, str]:
    headers = {"User-Agent": "japanese-zero-query-ngram/0.1.0 (zero-cache-stream)"}
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


class HttpRangeReader(io.RawIOBase):
    """Seekable read-only file-like object over HTTP `Range` requests with bounded RAM block cache."""

    def __init__(
        self,
        url: str,
        *,
        block_size: int = 2 * 1024 * 1024,
        max_cached_blocks: int = 8,
        timeout: float = 45.0,
    ) -> None:
        super().__init__()
        self._url = url
        self._block_size = block_size
        self._max_cached_blocks = max_cached_blocks
        self._timeout = timeout
        self._headers = _auth_headers()
        self._pos = 0
        self._size = self._probe_size()
        self._blocks: OrderedDict[int, bytes] = OrderedDict()

    def _probe_size(self) -> int:
        req = urllib.request.Request(
            self._url,
            headers={**self._headers, "Range": "bytes=0-0"},
        )
        with urllib.request.urlopen(req, timeout=self._timeout) as resp:
            content_range = resp.headers.get("Content-Range")
            if content_range and "/" in content_range:
                return int(content_range.rsplit("/", 1)[1])
            content_len = resp.headers.get("Content-Length")
            if content_len:
                return int(content_len)
        raise RuntimeError(f"Unable to determine remote file size for {self._url}")

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self._pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            new_pos = offset
        elif whence == io.SEEK_CUR:
            new_pos = self._pos + offset
        elif whence == io.SEEK_END:
            new_pos = self._size + offset
        else:
            raise ValueError(f"Invalid whence: {whence}")
        if new_pos < 0:
            raise ValueError("Negative seek position")
        self._pos = min(new_pos, self._size)
        return self._pos

    def _fetch_range(self, start: int, end_inclusive: int) -> bytes:
        last_err: Exception | None = None
        for _attempt in range(3):
            try:
                req = urllib.request.Request(
                    self._url,
                    headers={**self._headers, "Range": f"bytes={start}-{end_inclusive}"},
                )
                with urllib.request.urlopen(req, timeout=self._timeout) as resp:
                    return resp.read()
            except (urllib.error.URLError, TimeoutError, ConnectionError) as err:
                last_err = err
        raise RuntimeError(f"HTTP Range fetch failed for {self._url} [{start}-{end_inclusive}]: {last_err}")

    def _get_block(self, block_idx: int) -> bytes:
        cached = self._blocks.get(block_idx)
        if cached is not None:
            self._blocks.move_to_end(block_idx)
            return cached
        start = block_idx * self._block_size
        end = min(start + self._block_size, self._size) - 1
        data = self._fetch_range(start, end)
        self._blocks[block_idx] = data
        if len(self._blocks) > self._max_cached_blocks:
            self._blocks.popitem(last=False)
        return data

    def read(self, size: int = -1) -> bytes:
        if self._pos >= self._size:
            return b""
        if size is None or size < 0:
            size = self._size - self._pos
        remaining = min(size, self._size - self._pos)
        if remaining <= 0:
            return b""

        # Large contiguous reads (e.g., an entire Parquet column chunk > 2 blocks): fetch directly
        # without evicting metadata blocks.
        if remaining > self._block_size * 2:
            data = self._fetch_range(self._pos, self._pos + remaining - 1)
            self._pos += len(data)
            return data

        chunks: list[bytes] = []
        while remaining > 0 and self._pos < self._size:
            block_idx = self._pos // self._block_size
            within = self._pos % self._block_size
            block = self._get_block(block_idx)
            if within >= len(block):
                break
            take = min(remaining, len(block) - within)
            chunks.append(block[within : within + take])
            self._pos += take
            remaining -= take
        return b"".join(chunks)

    def readinto(self, b: bytearray | memoryview) -> int:
        mv = memoryview(b)
        data = self.read(len(mv))
        n = len(data)
        mv[:n] = data
        return n


@dataclass
class DomainStreamStats:
    docs_read: int = 0
    docs_accepted: int = 0
    sentences_accepted: int = 0
    sentences_leaked: int = 0


@dataclass(frozen=True)
class StreamedDocument:
    domain_id: int
    doc_uid: int
    sentences: tuple[str, ...]


@dataclass(frozen=True)
class CorpusStreamBudgets:
    max_fineweb_docs: int = 60_000
    max_chat_dialogues: int = 20_000
    max_wikimedia_docs: int = 20_000
    max_arena_records: int = 30_000
    max_aozora_works: int = 1_500


def stream_all_pinned_corpora(
    budgets: CorpusStreamBudgets,
    leak_filter: BenchmarkLeakFilter,
) -> tuple[Iterator[StreamedDocument], dict[str, DomainStreamStats]]:
    """Return an iterator yielding cleaned `StreamedDocument` items across all 5 pinned sources."""
    stats: dict[str, DomainStreamStats] = {k: DomainStreamStats() for k in PINNED_SOURCES}

    def _generator() -> Iterator[StreamedDocument]:
        next_doc_uid = 1

        # 1. RealPersonaChat (spoken/chat Japanese)
        if budgets.max_chat_dialogues > 0:
            spec = PINNED_SOURCES["chat_persona"]
            st = stats["chat_persona"]
            for rel_file in spec.files:
                if st.docs_read >= budgets.max_chat_dialogues:
                    break
                url = build_hf_resolve_url(spec.repo_id, spec.revision, rel_file)
                with HttpRangeReader(url) as reader:
                    pf = pq.ParquetFile(reader)
                    for batch in pf.iter_batches(batch_size=512, columns=["conversations"]):
                        for conv in batch.column(0).to_pylist():
                            if st.docs_read >= budgets.max_chat_dialogues:
                                break
                            st.docs_read += 1
                            if not isinstance(conv, list):
                                continue
                            sents: list[str] = []
                            for idx, turn in enumerate(conv):
                                if not isinstance(turn, dict):
                                    continue
                                cleaned_turn = strip_real_persona_chat_prompt(
                                    idx, str(turn.get("value") or "")
                                )
                                if not cleaned_turn:
                                    continue
                                for s in split_and_filter_sentences(
                                    cleaned_turn,
                                    require_terminal_punct=False,
                                    min_chars=6,
                                ):
                                    if leak_filter.is_leaked(s):
                                        st.sentences_leaked += 1
                                        continue
                                    sents.append(s)
                            if sents:
                                st.docs_accepted += 1
                                st.sentences_accepted += len(sents)
                                yield StreamedDocument(spec.domain_id, next_doc_uid, tuple(sents))
                                next_doc_uid += 1

        # 2. LLM-jp Chatbot Arena (strictly user prompts only, CC BY 4.0)
        if budgets.max_arena_records > 0:
            spec = PINNED_SOURCES["arena_user"]
            st = stats["arena_user"]
            seen_user_prompts: set[int] = set()
            for rel_file in spec.files:
                if st.docs_read >= budgets.max_arena_records:
                    break
                url = build_hf_resolve_url(spec.repo_id, spec.revision, rel_file)
                req = urllib.request.Request(url, headers=_auth_headers())
                with urllib.request.urlopen(req, timeout=60) as resp:
                    for raw_line in resp:
                        if st.docs_read >= budgets.max_arena_records:
                            break
                        st.docs_read += 1
                        line_str = raw_line.decode("utf-8", errors="replace").strip()
                        if not line_str:
                            continue
                        obj = json.loads(line_str)
                        if obj.get("language") != "ja":
                            continue
                        mod = obj.get("openai_moderation")
                        if isinstance(mod, dict) and mod.get("flagged"):
                            continue
                        sents = []
                        for turn in obj.get("conversation_a") or ():
                            if not isinstance(turn, dict) or turn.get("role") != "user":
                                continue
                            content = str(turn.get("content") or "").strip()
                            if not content:
                                continue
                            h = hash(content)
                            if h in seen_user_prompts:
                                continue
                            seen_user_prompts.add(h)
                            for s in split_and_filter_sentences(
                                content,
                                require_terminal_punct=False,
                                check_ai_meta=True,
                                min_chars=8,
                            ):
                                if leak_filter.is_leaked(s):
                                    st.sentences_leaked += 1
                                    continue
                                sents.append(s)
                        if sents:
                            st.docs_accepted += 1
                            st.sentences_accepted += len(sents)
                            yield StreamedDocument(spec.domain_id, next_doc_uid, tuple(sents))
                            next_doc_uid += 1

        # 3. FineWeb-2 Japanese web prose
        if budgets.max_fineweb_docs > 0:
            spec = PINNED_SOURCES["fineweb2"]
            st = stats["fineweb2"]
            for rel_file in spec.files:
                if st.docs_read >= budgets.max_fineweb_docs:
                    break
                url = build_hf_resolve_url(spec.repo_id, spec.revision, rel_file)
                with HttpRangeReader(url, block_size=4 * 1024 * 1024, max_cached_blocks=6) as reader:
                    pf = pq.ParquetFile(reader)
                    for batch in pf.iter_batches(batch_size=1024, columns=["text"]):
                        for text in batch.column(0).to_pylist():
                            if st.docs_read >= budgets.max_fineweb_docs:
                                break
                            st.docs_read += 1
                            if not isinstance(text, str) or not text:
                                continue
                            sents = []
                            for s in split_and_filter_sentences(
                                text,
                                require_terminal_punct=True,
                                min_chars=10,
                            ):
                                if leak_filter.is_leaked(s):
                                    st.sentences_leaked += 1
                                    continue
                                sents.append(s)
                            if sents:
                                st.docs_accepted += 1
                                st.sentences_accepted += len(sents)
                                yield StreamedDocument(spec.domain_id, next_doc_uid, tuple(sents))
                                next_doc_uid += 1

        # 4. Japanese Wikipedia natural prose
        if budgets.max_wikimedia_docs > 0:
            spec = PINNED_SOURCES["wikimedia"]
            st = stats["wikimedia"]
            for rel_file in spec.files:
                if st.docs_read >= budgets.max_wikimedia_docs:
                    break
                url = build_hf_resolve_url(spec.repo_id, spec.revision, rel_file)
                with HttpRangeReader(url, block_size=4 * 1024 * 1024, max_cached_blocks=6) as reader:
                    pf = pq.ParquetFile(reader)
                    for batch in pf.iter_batches(batch_size=512, columns=["text"]):
                        for text in batch.column(0).to_pylist():
                            if st.docs_read >= budgets.max_wikimedia_docs:
                                break
                            st.docs_read += 1
                            if not isinstance(text, str) or not text:
                                continue
                            cleaned_doc = clean_wikipedia_article(text)
                            if not cleaned_doc:
                                continue
                            sents = []
                            for s in split_and_filter_sentences(
                                cleaned_doc,
                                require_terminal_punct=True,
                                min_chars=12,
                            ):
                                if leak_filter.is_leaked(s):
                                    st.sentences_leaked += 1
                                    continue
                                sents.append(s)
                            if sents:
                                st.docs_accepted += 1
                                st.sentences_accepted += len(sents)
                                yield StreamedDocument(spec.domain_id, next_doc_uid, tuple(sents))
                                next_doc_uid += 1

        # 5. Aozora Bunko Clean (modern orthography + public domain only)
        if budgets.max_aozora_works > 0:
            spec = PINNED_SOURCES["aozora_modern"]
            st = stats["aozora_modern"]
            for rel_file in spec.files:
                if st.docs_read >= budgets.max_aozora_works:
                    break
                url = build_hf_resolve_url(spec.repo_id, spec.revision, rel_file)
                req = urllib.request.Request(url, headers=_auth_headers())
                with urllib.request.urlopen(req, timeout=60) as resp:
                    gz = gzip.GzipFile(fileobj=resp)
                    for raw_line in gz:
                        if st.docs_read >= budgets.max_aozora_works:
                            break
                        line_str = raw_line.decode("utf-8", errors="replace").strip()
                        if not line_str:
                            continue
                        obj = json.loads(line_str)
                        if not is_modern_aozora_record(obj):
                            continue
                        st.docs_read += 1
                        # Limit per-book sentence slice so one long novel cannot skew document diversity
                        text = str(obj.get("text") or "")[:25_000]
                        sents = []
                        for s in split_and_filter_sentences(
                            text,
                            require_terminal_punct=True,
                            check_archaic=True,
                            min_chars=10,
                        ):
                            if leak_filter.is_leaked(s):
                                st.sentences_leaked += 1
                                continue
                            sents.append(s)
                        if sents:
                            st.docs_accepted += 1
                            st.sentences_accepted += len(sents)
                            yield StreamedDocument(spec.domain_id, next_doc_uid, tuple(sents))
                            next_doc_uid += 1

    return _generator(), stats
