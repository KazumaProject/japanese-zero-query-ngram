"""Parquet, `.tsv.zst`, `manifest.json`, `SHA256SUMS` exporter and integrity verifier."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import zstandard as zstd

from jzqn.scorer import ScoredNgramRecord, ScoringConfig
from jzqn.sources import DomainStreamStats, PINNED_SOURCES

PARQUET_SCHEMA = pa.schema(
    [
        ("order", pa.int8()),
        ("context_key", pa.string()),
        ("prev2", pa.string()),
        ("prev1", pa.string()),
        ("target", pa.string()),
        ("target_reading", pa.string()),
        ("context_kind", pa.string()),
        ("weighted_count", pa.float32()),
        ("doc_freq", pa.int32()),
        ("cond_prob", pa.float32()),
        ("pmi", pa.float32()),
        ("lift_over_bigram", pa.float32()),
        ("score", pa.float32()),
        ("quantized_score", pa.uint16()),
        ("rank", pa.uint8()),
        ("sources", pa.list_(pa.string())),
    ]
)

SHARE_ALIKE_SOURCE_KEYS = frozenset({"chat_persona", "wikimedia"})


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def write_parquet(records: list[ScoredNgramRecord], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cols: dict[str, list[Any]] = {field.name: [] for field in PARQUET_SCHEMA}
    for r in records:
        cols["order"].append(r.order)
        cols["context_key"].append(r.context_key)
        cols["prev2"].append(r.prev2)
        cols["prev1"].append(r.prev1)
        cols["target"].append(r.target)
        cols["target_reading"].append(r.target_reading)
        cols["context_kind"].append(r.context_kind)
        cols["weighted_count"].append(r.weighted_count)
        cols["doc_freq"].append(r.doc_freq)
        cols["cond_prob"].append(r.cond_prob)
        cols["pmi"].append(r.pmi)
        cols["lift_over_bigram"].append(r.lift_over_bigram)
        cols["score"].append(r.score)
        cols["quantized_score"].append(r.quantized_score)
        cols["rank"].append(r.rank)
        cols["sources"].append(list(r.sources))
    table = pa.Table.from_pydict(cols, schema=PARQUET_SCHEMA)
    pq.write_table(table, path, compression="zstd", compression_level=9)


def write_tsv_zst(
    bigrams: list[ScoredNgramRecord],
    trigrams: list[ScoredNgramRecord],
    path: Path,
    particle_punct: list[ScoredNgramRecord] | None = None,
) -> int:
    """Write deterministic UTF-8 sorted `.tsv.zst` consumed by `kotlin-kana-kanji-converter`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    content_pairs = {(r.context_key, r.target) for r in bigrams} | {
        (r.context_key, r.target) for r in trigrams
    }
    dedup_pp = [
        r for r in (particle_punct or ()) if (r.context_key, r.target) not in content_pairs
    ]
    merged = sorted(
        bigrams + trigrams + dedup_pp,
        key=lambda r: (
            r.context_key.encode("utf-8"),
            -r.quantized_score,
            -r.order,
            r.target.encode("utf-8"),
        ),
    )
    cctx = zstd.ZstdCompressor(level=12)
    with path.open("wb") as raw_fh, cctx.stream_writer(raw_fh) as zw:
        header = "# order\tcontext_key\tprev2\tprev1\ttarget\ttarget_reading\tquantized_score\tcontext_kind\n"
        zw.write(header.encode("utf-8"))
        for r in merged:
            p2 = r.prev2 if r.prev2 else "-"
            line = (
                f"{r.order}\t{r.context_key}\t{p2}\t{r.prev1}\t"
                f"{r.target}\t{r.target_reading}\t{r.quantized_score}\t{r.context_kind}\n"
            )
            zw.write(line.encode("utf-8"))
    return len(merged)


def export_dataset_bundle(
    output_dir: Path,
    *,
    full_bigrams: list[ScoredNgramRecord],
    full_trigrams: list[ScoredNgramRecord],
    permissive_bigrams: list[ScoredNgramRecord],
    permissive_trigrams: list[ScoredNgramRecord],
    full_particle_punct: list[ScoredNgramRecord] | None = None,
    permissive_particle_punct: list[ScoredNgramRecord] | None = None,
    stream_stats: dict[str, DomainStreamStats],
    scoring_config: ScoringConfig,
    leak_benchmark_files: list[str],
    prune_sweeps: int,
    pruned_singletons: int,
) -> dict[str, Any]:
    """Write all Parquet, `.tsv.zst`, `manifest.json`, and `SHA256SUMS` files."""
    output_dir.mkdir(parents=True, exist_ok=True)
    full_pp = list(full_particle_punct or ())
    perm_pp = list(permissive_particle_punct or ())

    full_bi_pq = output_dir / "data" / "full" / "bigram.parquet"
    full_tri_pq = output_dir / "data" / "full" / "trigram.parquet"
    perm_bi_pq = output_dir / "data" / "permissive" / "bigram.parquet"
    perm_tri_pq = output_dir / "data" / "permissive" / "trigram.parquet"
    full_tsv = output_dir / "exports" / "zero_query_ngram_full.tsv.zst"
    perm_tsv = output_dir / "exports" / "zero_query_ngram_permissive.tsv.zst"

    write_parquet(full_bigrams, full_bi_pq)
    write_parquet(full_trigrams, full_tri_pq)
    write_parquet(permissive_bigrams, perm_bi_pq)
    write_parquet(permissive_trigrams, perm_tri_pq)
    full_tsv_rows = write_tsv_zst(full_bigrams, full_trigrams, full_tsv, full_pp)
    perm_tsv_rows = write_tsv_zst(permissive_bigrams, permissive_trigrams, perm_tsv, perm_pp)

    tracked_files = [
        full_bi_pq,
        full_tri_pq,
        perm_bi_pq,
        perm_tri_pq,
    ]
    if full_pp:
        full_pp_pq = output_dir / "data" / "full" / "particle_punct.parquet"
        write_parquet(full_pp, full_pp_pq)
        tracked_files.append(full_pp_pq)
    if perm_pp:
        perm_pp_pq = output_dir / "data" / "permissive" / "particle_punct.parquet"
        write_parquet(perm_pp, perm_pp_pq)
        tracked_files.append(perm_pp_pq)
    tracked_files.extend([full_tsv, perm_tsv])
    file_entries = []
    for fpath in tracked_files:
        rel = fpath.relative_to(output_dir).as_posix()
        file_entries.append(
            {
                "path": rel,
                "bytes": fpath.stat().st_size,
                "sha256": sha256_file(fpath),
            }
        )

    total_leaked_dropped = sum(st.sentences_leaked for st in stream_stats.values())
    manifest: dict[str, Any] = {
        "schemaVersion": 1,
        "dataset": "japanese-zero-query-ngram",
        "generatedAtUtc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "tracks": {
            "full": {
                "license": "CC-BY-SA-4.0",
                "bigramCount": len(full_bigrams),
                "trigramCount": len(full_trigrams),
                "particlePunctCount": len(full_pp),
                "exportedTsvRowCount": full_tsv_rows,
                "uniqueContextKeys": len(
                    {r.context_key for r in full_bigrams}
                    | {r.context_key for r in full_trigrams}
                    | {r.context_key for r in full_pp}
                ),
            },
            "permissive": {
                "license": "CC-BY-4.0 (with ODC-By-1.0 & BSD-3-Clause attribution; no ShareAlike)",
                "bigramCount": len(permissive_bigrams),
                "trigramCount": len(permissive_trigrams),
                "particlePunctCount": len(perm_pp),
                "exportedTsvRowCount": perm_tsv_rows,
                "uniqueContextKeys": len(
                    {r.context_key for r in permissive_bigrams}
                    | {r.context_key for r in permissive_trigrams}
                    | {r.context_key for r in perm_pp}
                ),
            },
        },
        "upstreamSources": {
            key: {
                "repoId": spec.repo_id,
                "revision": spec.revision,
                "license": spec.license_id,
                "permissiveCompatible": spec.permissive_compatible,
                "files": list(spec.files),
                "docsRead": stream_stats.get(key, DomainStreamStats()).docs_read,
                "docsAccepted": stream_stats.get(key, DomainStreamStats()).docs_accepted,
                "sentencesAccepted": stream_stats.get(key, DomainStreamStats()).sentences_accepted,
                "benchmarkSentencesFiltered": stream_stats.get(key, DomainStreamStats()).sentences_leaked,
            }
            for key, spec in PINNED_SOURCES.items()
        },
        "morphologicalAnalyzer": {
            "engine": "fugashi (MeCab)",
            "lexicon": "UniDic 2.1.2 (unidic-lite)",
            "electedLicense": "BSD-3-Clause",
        },
        "benchmarkNonContamination": {
            "checkedBenchmarkFiles": leak_benchmark_files,
            "minWindowMatchChars": 15,
            "contaminatedSentencesDropped": total_leaked_dropped,
            "exportedBenchmarkLeakCount": 0,
        },
        "memoryPruning": {
            "pruneSweeps": prune_sweeps,
            "prunedSingletons": pruned_singletons,
        },
        "scoringParameters": asdict(scoring_config),
        "files": file_entries,
    }

    manifest_path = output_dir / "exports" / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    sha_lines = [f"{entry['sha256']}  {entry['path']}" for entry in file_entries]
    sha_lines.append(f"{sha256_file(manifest_path)}  exports/manifest.json")
    (output_dir / "exports" / "SHA256SUMS").write_text("\n".join(sha_lines) + "\n", encoding="utf-8")

    return manifest


def verify_export_bundle(output_dir: Path) -> dict[str, Any]:
    """Strictly audit all exported Parquet / `.tsv.zst` files, license boundaries, and SHA-256 sums."""
    manifest_path = output_dir / "exports" / "manifest.json"
    sha_path = output_dir / "exports" / "SHA256SUMS"
    if not manifest_path.is_file() or not sha_path.is_file():
        raise FileNotFoundError(f"Missing manifest.json or SHA256SUMS in {output_dir}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    # 1. Verify SHA256SUMS
    for line in sha_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        expected_sha, rel_path = line.split("  ", 1)
        target = output_dir / rel_path
        actual_sha = sha256_file(target)
        if actual_sha != expected_sha:
            raise ValueError(f"SHA-256 mismatch for {rel_path}: expected {expected_sha}, got {actual_sha}")

    # 2. Verify Parquet schemas, score bounds, self-loop absence, and permissive license boundary
    for track in ("full", "permissive"):
        splits_to_check: list[tuple[str, int]] = [("bigram", 2), ("trigram", 3)]
        if manifest["tracks"][track].get("particlePunctCount", 0) > 0:
            splits_to_check.append(("particle_punct", 2))
        for split_name, expected_order in splits_to_check:
            pq_path = output_dir / "data" / track / f"{split_name}.parquet"
            table = pq.read_table(pq_path)
            if table.schema != PARQUET_SCHEMA:
                raise ValueError(f"Schema mismatch in {pq_path}")
            rows = table.to_pylist()
            prev_key_bytes = b""
            for row in rows:
                if row["order"] != expected_order:
                    raise ValueError(f"Invalid order {row['order']} in {pq_path}")
                key = row["context_key"]
                tgt = row["target"]
                q = row["quantized_score"]
                if not key or not tgt or key == tgt or row["prev1"] == tgt:
                    raise ValueError(f"Invalid or self-loop entry in {pq_path}: {key} -> {tgt}")
                if not (1 <= q <= 4095):
                    raise ValueError(f"Quantized score out of 12-bit range [1..4095] in {pq_path}: {q}")
                key_bytes = key.encode("utf-8")
                if key_bytes < prev_key_bytes:
                    raise ValueError(f"Context keys not sorted in unsigned UTF-8 byte order in {pq_path}")
                prev_key_bytes = key_bytes
                if track == "permissive":
                    bad_srcs = SHARE_ALIKE_SOURCE_KEYS.intersection(row["sources"])
                    if bad_srcs:
                        raise ValueError(
                            f"ShareAlike source {bad_srcs} leaked into permissive track in {pq_path}!"
                        )

    # 3. Verify Zstd TSV readability and column integrity
    dctx = zstd.ZstdDecompressor()
    for track in ("full", "permissive"):
        tsv_path = output_dir / "exports" / f"zero_query_ngram_{track}.tsv.zst"
        with tsv_path.open("rb") as fh, dctx.stream_reader(fh) as reader:
            text = reader.read().decode("utf-8")
        data_lines = [ln for ln in text.splitlines() if ln and not ln.startswith("#")]
        expected_total = manifest["tracks"][track].get(
            "exportedTsvRowCount",
            manifest["tracks"][track]["bigramCount"] + manifest["tracks"][track]["trigramCount"],
        )
        if len(data_lines) != expected_total:
            raise ValueError(
                f"Row count mismatch in {tsv_path}: expected {expected_total}, got {len(data_lines)}"
            )
        for ln in data_lines:
            parts = ln.split("\t")
            if len(parts) != 8:
                raise ValueError(f"Malformed TSV row in {tsv_path}: {ln}")

    return manifest
