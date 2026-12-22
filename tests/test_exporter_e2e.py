"""End-to-end tests for curated TSV rules, Parquet/Zstd export bundle, and SHA-256 verification."""

from __future__ import annotations

from pathlib import Path

import pytest

from jzqn.aggregator import InMemoryNgramAggregator
from jzqn.chunker import PhraseletChunker
from jzqn.exporter import export_dataset_bundle, verify_export_bundle
from jzqn.hf_publish import publish_to_huggingface
from jzqn.scorer import ScoringConfig, load_curated_rules, score_particle_punct_track, score_track
from jzqn.sources import DOMAIN_CHAT_PERSONA, DOMAIN_FINEWEB2, DomainStreamStats

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_real_curated_tsv_files_parse_cleanly_and_export_e2e(tmp_path: Path) -> None:
    chunker = PhraseletChunker()
    curated_files = sorted((REPO_ROOT / "curated").glob("*.tsv"))
    assert len(curated_files) == 4

    rules = load_curated_rules(curated_files, chunker=chunker)
    assert len(rules) >= 200
    # Verify both bigrams and trigrams exist in curated rules
    assert any(r.order == 2 and r.context_key == "お疲れ様" and r.target == "です" for r in rules)
    assert any(
        r.order == 3 and r.context_key == "ご確認のほど" and r.target == "よろしくお願いいたします"
        for r in rules
    )

    agg = InMemoryNgramAggregator()
    sample_sents_web = [
        "資料をご確認のうえ返信をお願いします。",
        "問題点を整理して明日までにご連絡いたします。",
        "可能性があるため事前に準備を進めています。",
    ]
    sample_sents_chat = [
        "今日の晩御飯は何を食べますか？",
        "これから家に帰るところです。",
    ]
    for doc_uid in range(1, 6):
        trs_w = []
        pp_w = []
        for s in sample_sents_web:
            trs_w.extend(chunker.extract_transitions(s))
            pp_w.extend(chunker.extract_particle_and_punct_transitions(s))
        agg.observe_document_transitions(DOMAIN_FINEWEB2, doc_uid, trs_w)
        agg.observe_particle_punct_transitions(DOMAIN_FINEWEB2, doc_uid, pp_w)

        trs_c = []
        pp_c = []
        for s in sample_sents_chat:
            trs_c.extend(chunker.extract_transitions(s))
            pp_c.extend(chunker.extract_particle_and_punct_transitions(s))
        agg.observe_document_transitions(DOMAIN_CHAT_PERSONA, 100 + doc_uid, trs_c)
        agg.observe_particle_punct_transitions(DOMAIN_CHAT_PERSONA, 100 + doc_uid, pp_c)

    cfg = ScoringConfig(
        min_bigram_doc_freq=3,
        min_chat_bigram_doc_freq=3,
        min_trigram_doc_freq=3,
        min_particle_punct_doc_freq=3,
    )
    full_bi, full_tri = score_track(agg, rules, permissive_only=False, cfg=cfg)
    full_pp = score_particle_punct_track(agg, permissive_only=False, cfg=cfg)
    perm_bi, perm_tri = score_track(agg, rules, permissive_only=True, cfg=cfg)
    perm_pp = score_particle_punct_track(agg, permissive_only=True, cfg=cfg)
    assert any(r.context_key == "資料" and r.target == "を" for r in full_pp)
    assert any(r.context_key == "お疲れ様です" and r.target == "。" for r in full_pp)

    out_dir = tmp_path / "bundle"
    export_dataset_bundle(
        out_dir,
        full_bigrams=full_bi,
        full_trigrams=full_tri,
        permissive_bigrams=perm_bi,
        permissive_trigrams=perm_tri,
        full_particle_punct=full_pp,
        permissive_particle_punct=perm_pp,
        stream_stats={"fineweb2": DomainStreamStats(5, 5, 15, 0)},
        scoring_config=cfg,
        leak_benchmark_files=["ajimee.jsonl", "anthy.jsonl"],
        prune_sweeps=0,
        pruned_singletons=0,
    )

    manifest = verify_export_bundle(out_dir)
    assert manifest["tracks"]["full"]["bigramCount"] > manifest["tracks"]["permissive"]["bigramCount"]

    # Dry-run HF publish check
    dry_msg = publish_to_huggingface(
        repo_root=REPO_ROOT,
        artifact_dir=out_dir,
        hf_repo_id="KazumaNaka/japanese-zero-query-ngram",
        dry_run=True,
    )
    assert "[DRY-RUN]" in dry_msg

    # Tampering with a file must be caught by SHA256SUMS verification
    (out_dir / "exports" / "zero_query_ngram_permissive.tsv.zst").write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        verify_export_bundle(out_dir)
