"""Unit tests for bounded-RAM aggregation, domain mixture scoring, license separation, and lift pruning."""

from __future__ import annotations

from jzqn.aggregator import InMemoryNgramAggregator
from jzqn.chunker import ExtractedTransition
from jzqn.scorer import CuratedRule, ScoringConfig, score_track
from jzqn.sources import DOMAIN_ARENA_USER, DOMAIN_CHAT_PERSONA, DOMAIN_FINEWEB2


def test_document_frequency_deduplicates_within_same_doc_and_sweeps_singletons() -> None:
    agg = InMemoryNgramAggregator(max_active_edges=100)
    tr = ExtractedTransition(prev2="", prev1="確認を", target="お願いします", target_reading="おねがいします", context_kind="bunsetsu")
    noise = ExtractedTransition(prev2="", prev1="一回だけ", target="出た表現", target_reading="でたひょうげん", context_kind="bunsetsu")

    # Repeat 5 times inside the SAME document -> doc_freq must still be 1
    agg.observe_document_transitions(DOMAIN_FINEWEB2, doc_uid=10, transitions=[tr] * 5 + [noise])
    # Second distinct document for `tr` -> doc_freq becomes 2
    agg.observe_document_transitions(DOMAIN_FINEWEB2, doc_uid=11, transitions=[tr])

    dropped = agg.sweep_singletons(max_df_to_drop=1)
    assert dropped == 1
    assert len(agg.edges) == 1
    remaining_acc = next(iter(agg.edges.values()))
    assert remaining_acc.doc_freq_full == 2
    assert remaining_acc.domain_counts[DOMAIN_FINEWEB2] == 6


def test_license_track_isolation_and_trigram_lift_pruning() -> None:
    agg = InMemoryNgramAggregator()

    # Web expression (permissive-compatible: ODC-By) across 6 distinct docs
    for doc_id in range(1, 7):
        agg.observe_document_transitions(
            DOMAIN_FINEWEB2,
            doc_uid=doc_id,
            transitions=[
                ExtractedTransition("", "資料を", "公開しました", "こうかいしました", "bunsetsu"),
                ExtractedTransition("", "ありがとう", "ございます", "ございます", "bunsetsu"),
                ExtractedTransition("", "ありがとう", "ございました", "ございました", "bunsetsu"),
                # Redundant trigram with identical ratio to bigram -> should be pruned if in top3 & low lift
                ExtractedTransition("今日は", "資料を", "公開しました", "こうかいしました", "bunsetsu"),
            ],
        )
    # High-lift trigram: 'お誕生日 + おめでとう -> ございます' vs general
    for doc_id in range(20, 26):
        agg.observe_document_transitions(
            DOMAIN_ARENA_USER,
            doc_uid=doc_id,
            transitions=[
                ExtractedTransition("", "おめでとう", "ございます", "ございます", "bunsetsu"),
                ExtractedTransition("", "おめでとう", "ございました", "ございました", "bunsetsu"),
                ExtractedTransition("", "おめでとう", "ございます", "ございます", "bunsetsu"),
                ExtractedTransition("ご卒業", "おめでとう", "ございます", "ございます", "bunsetsu"),
                ExtractedTransition("昨日", "おめでとう", "と言った", "といった", "bunsetsu"),
            ],
        )

    # ShareAlike-only chat expression (CC-BY-SA-4.0: DOMAIN_CHAT_PERSONA)
    for doc_id in range(100, 107):
        agg.observe_document_transitions(
            DOMAIN_CHAT_PERSONA,
            doc_uid=doc_id,
            transitions=[
                ExtractedTransition("", "晩御飯は", "何にしますか", "なににしますか", "bunsetsu"),
            ],
        )

    cfg = ScoringConfig(
        min_bigram_doc_freq=3,
        min_chat_bigram_doc_freq=3,
        min_trigram_doc_freq=3,
        min_trigram_lift=1.8,
    )
    curated = [
        CuratedRule(prev2="", prev1="お疲れ様", target="です", target_reading="です", rank_in_rule=0),
    ]

    full_bi, full_tri = score_track(agg, curated, permissive_only=False, cfg=cfg)
    perm_bi, perm_tri = score_track(agg, curated, permissive_only=True, cfg=cfg)

    full_pairs = {(r.context_key, r.target) for r in full_bi}
    perm_pairs = {(r.context_key, r.target) for r in perm_bi}

    # ShareAlike chat entry appears in `full` but MUST NOT leak into `permissive`
    assert ("晩御飯は", "何にしますか") in full_pairs
    assert ("晩御飯は", "何にしますか") not in perm_pairs
    for rec in perm_bi + perm_tri:
        assert "chat_persona" not in rec.sources
        assert "wikimedia" not in rec.sources

    # Curated rule appears in both tracks at top score
    assert ("お疲れ様", "です") in full_pairs
    assert ("お疲れ様", "です") in perm_pairs

    # High-lift unseen-in-top3 trigram ('昨日 + おめでとう -> と言った') is kept,
    # while redundant low-lift trigram ('今日は + 資料を -> 公開しました', lift ~ 1.0 & already top-1) is pruned!
    perm_tri_pairs = {(r.context_key, r.target) for r in perm_tri}
    assert ("昨日おめでとう", "と言った") in perm_tri_pairs
    assert ("今日は資料を", "公開しました") not in perm_tri_pairs
