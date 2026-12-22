"""Command-line interface for building, verifying, inspecting, and publishing `japanese-zero-query-ngram`."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import zstandard as zstd

from jzqn.aggregator import InMemoryNgramAggregator
from jzqn.chunker import PhraseletChunker
from jzqn.exporter import export_dataset_bundle, verify_export_bundle
from jzqn.hf_publish import publish_to_huggingface
from jzqn.normalize import BenchmarkLeakFilter
from jzqn.scorer import ScoringConfig, load_curated_rules, score_particle_punct_track, score_track
from jzqn.sources import CorpusStreamBudgets, stream_all_pinned_corpora


def _cmd_build(args: argparse.Namespace) -> int:
    t0 = time.monotonic()
    repo_root = Path(args.repo_root).resolve()
    output_dir = Path(args.output_dir).resolve()
    curated_dir = repo_root / "curated"
    curated_paths = sorted(curated_dir.glob("*.tsv"))

    leak_paths = [Path(p).resolve() for p in (args.benchmark_leak_jsonl or ())]
    leak_filter = BenchmarkLeakFilter.from_benchmark_jsonls(leak_paths)
    print(
        f"[jzqn] Loaded leak filter from {leak_filter.source_files} "
        f"(exact={len(leak_filter.exact_canonicals)}, 15-gram_windows={len(leak_filter.window_grams)})",
        flush=True,
    )

    chunker = PhraseletChunker()
    curated_rules = load_curated_rules(curated_paths, chunker=chunker)
    print(f"[jzqn] Loaded {len(curated_rules)} curated zero-query rules from {len(curated_paths)} files", flush=True)

    budgets = CorpusStreamBudgets(
        max_fineweb_docs=args.max_fineweb_docs,
        max_chat_dialogues=args.max_chat_dialogues,
        max_wikimedia_docs=args.max_wikimedia_docs,
        max_arena_records=args.max_arena_records,
        max_aozora_works=args.max_aozora_works,
    )
    agg = InMemoryNgramAggregator(max_active_edges=args.max_active_edges)

    doc_iter, stream_stats = stream_all_pinned_corpora(budgets, leak_filter)
    docs_processed = 0
    for doc in doc_iter:
        doc_transitions = []
        doc_pp_transitions = []
        for sent in doc.sentences:
            c_trs, p_trs = chunker.extract_all_transitions(sent)
            doc_transitions.extend(c_trs)
            doc_pp_transitions.extend(p_trs)
        if doc_transitions:
            agg.observe_document_transitions(doc.domain_id, doc.doc_uid, doc_transitions)
        if doc_pp_transitions:
            agg.observe_particle_punct_transitions(doc.domain_id, doc.doc_uid, doc_pp_transitions)
        docs_processed += 1
        if docs_processed % 5000 == 0:
            elapsed = time.monotonic() - t0
            print(
                f"[jzqn] Streamed {docs_processed:,} docs in {elapsed:.1f}s | "
                f"active_edges={len(agg.edges):,} | vocab={len(agg.vocab):,} | sweeps={agg.prune_sweeps}",
                flush=True,
            )

    cfg = ScoringConfig(
        min_bigram_doc_freq=args.min_bigram_df,
        min_chat_bigram_doc_freq=args.min_chat_bigram_df,
        min_trigram_doc_freq=args.min_trigram_df,
        max_total_bigrams=args.max_total_bigrams,
        max_total_trigrams=args.max_total_trigrams,
    )
    print("[jzqn] Scoring `full` track (CC-BY-SA-4.0)...", flush=True)
    full_bi, full_tri = score_track(agg, curated_rules, permissive_only=False, cfg=cfg)
    full_pp = score_particle_punct_track(agg, permissive_only=False, cfg=cfg)
    print("[jzqn] Scoring `permissive` track (CC-BY-4.0 + ODC-By-1.0)...", flush=True)
    perm_bi, perm_tri = score_track(agg, curated_rules, permissive_only=True, cfg=cfg)
    perm_pp = score_particle_punct_track(agg, permissive_only=True, cfg=cfg)

    manifest = export_dataset_bundle(
        output_dir,
        full_bigrams=full_bi,
        full_trigrams=full_tri,
        permissive_bigrams=perm_bi,
        permissive_trigrams=perm_tri,
        full_particle_punct=full_pp,
        permissive_particle_punct=perm_pp,
        stream_stats=stream_stats,
        scoring_config=cfg,
        leak_benchmark_files=leak_filter.source_files,
        prune_sweeps=agg.prune_sweeps,
        pruned_singletons=agg.pruned_singletons,
    )
    verify_export_bundle(output_dir)
    elapsed = time.monotonic() - t0
    print(f"[jzqn] Build & verification succeeded in {elapsed:.1f}s:", flush=True)
    print(json.dumps(manifest["tracks"], ensure_ascii=False, indent=2), flush=True)
    return 0


def _cmd_verify(args: argparse.Namespace) -> int:
    manifest = verify_export_bundle(Path(args.output_dir).resolve())
    print(json.dumps(manifest["tracks"], ensure_ascii=False, indent=2))
    return 0


def _cmd_inspect(args: argparse.Namespace) -> int:
    tsv_path = Path(args.output_dir).resolve() / "exports" / f"zero_query_ngram_{args.track}.tsv.zst"
    keys_wanted = set(args.keys)
    dctx = zstd.ZstdDecompressor()
    with tsv_path.open("rb") as fh, dctx.stream_reader(fh) as reader:
        text = reader.read().decode("utf-8")
    by_key: dict[str, list[str]] = {k: [] for k in args.keys}
    for ln in text.splitlines():
        if not ln or ln.startswith("#"):
            continue
        order, ctx_key, _p2, _p1, tgt, _read, qscore, kind = ln.split("\t")
        if ctx_key in keys_wanted:
            by_key[ctx_key].append(f"{tgt} (q={qscore}, {order}g/{kind})")
    for k in args.keys:
        print(f"  {k} -> {by_key.get(k, [])}")
    return 0


def _cmd_publish_hf(args: argparse.Namespace) -> int:
    url = publish_to_huggingface(
        repo_root=Path(args.repo_root).resolve(),
        artifact_dir=Path(args.output_dir).resolve(),
        hf_repo_id=args.hf_repo_id,
        private=args.private,
        dry_run=args.dry_run,
    )
    print(url)
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="jzqn", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("build", help="Stream corpora in-memory (0 disk cache) and export n-gram dataset")
    b.add_argument("--repo-root", default=".")
    b.add_argument("--output-dir", default="artifacts/release")
    b.add_argument("--benchmark-leak-jsonl", nargs="*", default=[])
    b.add_argument("--max-fineweb-docs", type=int, default=60_000)
    b.add_argument("--max-chat-dialogues", type=int, default=20_000)
    b.add_argument("--max-wikimedia-docs", type=int, default=20_000)
    b.add_argument("--max-arena-records", type=int, default=30_000)
    b.add_argument("--max-aozora-works", type=int, default=1_500)
    b.add_argument("--max-active-edges", type=int, default=2_200_000)
    b.add_argument("--min-bigram-df", type=int, default=6)
    b.add_argument("--min-chat-bigram-df", type=int, default=4)
    b.add_argument("--min-trigram-df", type=int, default=4)
    b.add_argument("--max-total-bigrams", type=int, default=65_000)
    b.add_argument("--max-total-trigrams", type=int, default=35_000)
    b.set_defaults(func=_cmd_build)

    v = sub.add_parser("verify", help="Verify exported Parquet, TSV.zst, licenses, and SHA256SUMS")
    v.add_argument("--output-dir", default="artifacts/release")
    v.set_defaults(func=_cmd_verify)

    ins = sub.add_parser("inspect", help="Inspect top predictions for context keys")
    ins.add_argument("--output-dir", default="artifacts/release")
    ins.add_argument("--track", choices=["full", "permissive"], default="full")
    ins.add_argument("keys", nargs="+")
    ins.set_defaults(func=_cmd_inspect)

    pub = sub.add_parser("publish-hf", help="Publish verified dataset bundle to Hugging Face Hub")
    pub.add_argument("--repo-root", default=".")
    pub.add_argument("--output-dir", default="artifacts/release")
    pub.add_argument("--hf-repo-id", required=True)
    pub.add_argument("--private", action="store_true")
    pub.add_argument("--dry-run", action="store_true")
    pub.set_defaults(func=_cmd_publish_hf)

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
