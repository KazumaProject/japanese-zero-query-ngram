"""Text normalization, domain-specific boilerplate/prompt stripping, and benchmark leak filtering."""

from __future__ import annotations

import json
import re
import unicodedata
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# Character-class regexes
_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_WHITESPACE_RE = re.compile(r"[ \t\u3000]+")
_JA_CHAR_RE = re.compile(
    r"[\u3040-\u309f\u30a0-\u30ff\u4e00-\u9fff\u3005\u30fc\u3001\u3002\uff01\uff1f「」『』（）]"
)
_HIRAGANA_RE = re.compile(r"[\u3041-\u3096]")

# PII / Web noise patterns (sentences matching any of these are dropped whole)
_URL_OR_EMAIL_RE = re.compile(
    r"https?://\S+|www\.\S+|[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"
)
_PHONE_OR_POSTAL_RE = re.compile(
    r"(?:〒\s*\d{3}-\d{4})|(?:\b0\d{1,4}-\d{1,4}-\d{3,4}\b)"
)
_CODE_OR_MARKUP_RE = re.compile(
    r"```|<script|<div|<table|</p>|https?:|\{\{|\[\[Category:|^\s*[|#*=!>+\-]{2,}"
)
_REPEATED_SYMBOL_RE = re.compile(r"([!！?？wｗ笑ー〜~。、])\1{2,}")

# Archaic orthography markers (for Aozora modern-kana filtering)
_ARCHAIC_KANA_RE = re.compile(
    r"[ゐゑヰヱ]|(?:思ふ|言ふ|云ふ|給ふ|候ふ|てふ|けふ|きのふ|ゐる|ゐた|あつた|なつた|べからず|なりき)"
)

# AI roleplay / instruction prompt markers (for LLM-jp Chatbot Arena user prompts)
_AI_META_PROMPT_RE = re.compile(
    r"^(?:あなたは.{1,40}(?:です|として))|"
    r"(?:以下の(?:文章|テキスト|コード|文|英語|日本語|プログラム|条件|質問)を)|"
    r"(?:(?:要約|翻訳|添削|出力|リライト|箇条書きに|コードを書|実装)して(?:ください|下さい))|"
    r"(?:プロンプト|チャットボット|ロールプレイ)"
)

# Wikipedia section cutoffs and parenthetical lead annotations
_WIKI_STOP_HEADING_RE = re.compile(
    r"^\s*={2,}\s*(?:脚注|出典|参考文献|関連項目|外部リンク|注釈)\s*={2,}"
)
_WIKI_PAREN_RE = re.compile(r"（[^（）]{1,80}）|\([^()]{1,80}\)")

# Sentence boundary splitter
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[。！？!?])\s*|\n+")
_TERMINAL_PUNCT_CHARS = frozenset("。！？!?")

# Public baseline unsafe/profane/slur substring filter (kept clean and general;
# downstream converter additionally applies private DictionaryFilter snapshot).
_PUBLIC_BLOCKED_SUBSTRINGS: tuple[str, ...] = (
    "死ね",
    "殺す",
    "殺し",
    "自殺",
    "レイプ",
    "児童ポルノ",
    "覚醒剤",
    "覚せい剤",
    "大麻を",
    "闇バイト",
    "裏垢",
    "エロ動画",
    "無修正",
    "風俗嬢",
)


def normalize_text(text: str) -> str:
    """Apply NFKC normalization and collapse control/horizontal whitespace."""
    if not text:
        return ""
    cleaned = _CONTROL_RE.sub("", text)
    cleaned = unicodedata.normalize("NFKC", cleaned)
    cleaned = _WHITESPACE_RE.sub(" ", cleaned)
    return cleaned.strip()


def normalize_for_leak_check(text: str) -> str:
    """Canonicalize text for strict benchmark non-contamination matching."""
    norm = normalize_text(text)
    return re.sub(r"[\s、。！？!?「」『』（）()・,.]", "", norm)


def strip_real_persona_chat_prompt(turn_index: int, raw_value: str) -> str:
    """Strip synthetic SFT persona instruction preamble from RealPersonaChat turn 0."""
    if not raw_value:
        return ""
    if turn_index == 0 and (
        "あなたはチャットボットです" in raw_value
        or "以下の人物設定に基づいて" in raw_value
    ):
        parts = raw_value.split("\n\n")
        if len(parts) < 2:
            return ""
        # Keep only the actual greeting/utterance after the persona bullet block.
        candidate = parts[-1].strip()
        if candidate.startswith("・") or "ロールプレイを行い" in candidate:
            return ""
        return candidate
    return raw_value.strip()


def clean_wikipedia_article(raw_text: str) -> str:
    """Extract clean natural prose lines from a Japanese Wikipedia article."""
    if not raw_text:
        return ""
    kept_lines: list[str] = []
    for idx, raw_line in enumerate(raw_text.splitlines()):
        if _WIKI_STOP_HEADING_RE.match(raw_line):
            break
        stripped = raw_line.strip()
        if not stripped:
            continue
        # Skip headings, lists, tables, templates, or short title stubs
        if stripped[0] in "=*:|#{}!":
            continue
        if len(stripped) < 15 or "。" not in stripped:
            continue
        # Strip parenthetical reading/birth-death annotations especially common in lead paragraphs
        line = _WIKI_PAREN_RE.sub("", stripped) if idx < 3 else stripped
        kept_lines.append(line)
    return "\n".join(kept_lines)


def is_modern_aozora_record(record: Mapping[str, Any]) -> bool:
    """Return True iff an Aozora Bunko record is public-domain and modern orthography."""
    meta = record.get("meta")
    if not isinstance(meta, Mapping):
        return False
    if meta.get("文字遣い種別") != "新字新仮名":
        return False
    work_flag = meta.get("作品著作権フラグ")
    person_flag = meta.get("人物著作権フラグ")
    if work_flag is not None and work_flag != "なし":
        return False
    if person_flag is not None and person_flag != "なし":
        return False
    return True


def is_clean_sentence(
    sentence: str,
    *,
    require_terminal_punct: bool = False,
    check_archaic: bool = False,
    check_ai_meta: bool = False,
    min_chars: int = 8,
    max_chars: int = 180,
    min_ja_ratio: float = 0.68,
) -> bool:
    """Validate that a normalized sentence is natural, safe modern Japanese prose/dialogue."""
    if not sentence:
        return False
    length = len(sentence)
    if length < min_chars or length > max_chars:
        return False
    if require_terminal_punct and sentence[-1] not in _TERMINAL_PUNCT_CHARS:
        return False
    if not _HIRAGANA_RE.search(sentence):
        return False
    if _URL_OR_EMAIL_RE.search(sentence) or _PHONE_OR_POSTAL_RE.search(sentence):
        return False
    if _CODE_OR_MARKUP_RE.search(sentence) or _REPEATED_SYMBOL_RE.search(sentence):
        return False
    if check_archaic and _ARCHAIC_KANA_RE.search(sentence):
        return False
    if check_ai_meta and _AI_META_PROMPT_RE.search(sentence):
        return False
    for blocked in _PUBLIC_BLOCKED_SUBSTRINGS:
        if blocked in sentence:
            return False

    ja_count = len(_JA_CHAR_RE.findall(sentence))
    if ja_count / length < min_ja_ratio:
        return False
    return True


def split_and_filter_sentences(
    raw_text: str,
    *,
    require_terminal_punct: bool = False,
    check_archaic: bool = False,
    check_ai_meta: bool = False,
    min_chars: int = 8,
    max_chars: int = 180,
) -> list[str]:
    """Normalize text, split into candidate sentences, and apply quality/safety filters."""
    if not raw_text:
        return []
    result: list[str] = []
    for raw_part in _SENTENCE_SPLIT_RE.split(raw_text):
        norm = normalize_text(raw_part)
        if not norm:
            continue
        if is_clean_sentence(
            norm,
            require_terminal_punct=require_terminal_punct,
            check_archaic=check_archaic,
            check_ai_meta=check_ai_meta,
            min_chars=min_chars,
            max_chars=max_chars,
        ):
            result.append(norm)
    return result


def contains_public_blocked_term(text: str) -> bool:
    """Check whether a chunk or context key hits public safety exclusions."""
    return any(blocked in text for blocked in _PUBLIC_BLOCKED_SUBSTRINGS)


@dataclass
class BenchmarkLeakFilter:
    """Exact and sliding-window substring filter preventing benchmark contamination."""

    min_window_chars: int = 15
    exact_canonicals: set[str] = field(default_factory=set)
    window_grams: set[str] = field(default_factory=set)
    source_files: list[str] = field(default_factory=list)

    @classmethod
    def empty(cls, min_window_chars: int = 15) -> BenchmarkLeakFilter:
        return cls(min_window_chars=min_window_chars)

    @classmethod
    def from_texts(
        cls,
        texts: Iterable[str],
        *,
        min_window_chars: int = 15,
        source_files: Iterable[str] = (),
    ) -> BenchmarkLeakFilter:
        exact: set[str] = set()
        windows: set[str] = set()
        w = min_window_chars
        for raw in texts:
            canon = normalize_for_leak_check(raw)
            if len(canon) >= 6:
                exact.add(canon)
            if len(canon) >= w:
                for i in range(len(canon) - w + 1):
                    windows.add(canon[i : i + w])
        return cls(
            min_window_chars=w,
            exact_canonicals=exact,
            window_grams=windows,
            source_files=list(source_files),
        )

    @classmethod
    def from_benchmark_jsonls(
        cls,
        paths: Iterable[Path],
        *,
        min_window_chars: int = 15,
    ) -> BenchmarkLeakFilter:
        texts: list[str] = []
        recorded_sources: list[str] = []
        for path in paths:
            if not path.is_file():
                continue
            recorded_sources.append(path.name)
            raw_content = path.read_text(encoding="utf-8").strip()
            if not raw_content:
                continue
            objs: list[Mapping[str, Any]] = []
            if path.suffix.lower() == ".json":
                parsed = json.loads(raw_content)
                if isinstance(parsed, list):
                    objs = [x for x in parsed if isinstance(x, Mapping)]
                elif isinstance(parsed, Mapping):
                    for key in ("items", "data", "examples", "samples"):
                        if isinstance(parsed.get(key), list):
                            objs = [x for x in parsed[key] if isinstance(x, Mapping)]
                            break
            else:
                for line in raw_content.splitlines():
                    line = line.strip()
                    if line:
                        obj = json.loads(line)
                        if isinstance(obj, Mapping):
                            objs.append(obj)

            for obj in objs:
                left = str(obj.get("left") or obj.get("context_text") or "")
                right = str(obj.get("right") or obj.get("right_context_text") or "")
                target = str(obj.get("target") or "")
                reading = str(obj.get("reading") or obj.get("input") or "")
                sentence = str(obj.get("sentence") or obj.get("original_text") or "")
                answers = obj.get("acceptable_answers") or obj.get("expected_output") or []
                if sentence:
                    texts.append(sentence)
                if reading:
                    texts.append(reading)
                if target:
                    texts.append(left + target + right)
                    texts.append(target)
                for ans in answers:
                    if isinstance(ans, str) and ans:
                        texts.append(left + ans + right)
                        texts.append(ans)
                if left and right:
                    texts.append(left + right)
        return cls.from_texts(
            texts,
            min_window_chars=min_window_chars,
            source_files=recorded_sources,
        )

    def is_leaked(self, text: str) -> bool:
        """Return True if `text` matches or shares >= `min_window_chars` with any benchmark item."""
        if not self.exact_canonicals and not self.window_grams:
            return False
        canon = normalize_for_leak_check(text)
        if not canon:
            return False
        if canon in self.exact_canonicals:
            return True
        w = self.min_window_chars
        if len(canon) >= w and self.window_grams:
            for i in range(len(canon) - w + 1):
                if canon[i : i + w] in self.window_grams:
                    return True
        return False
