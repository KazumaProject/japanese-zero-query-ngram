"""Domain-normalized mixture scoring, PMI + entropy regularization, trigram lift pruning, and curation merge."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from jzqn.aggregator import (
    InMemoryNgramAggregator,
    KIND_CODE_TO_NAME,
)
from jzqn.chunker import PhraseletChunker, katakana_to_hiragana
from jzqn.normalize import contains_public_blocked_term, normalize_text
from jzqn.sources import (
    DOMAIN_AOZORA_MODERN,
    DOMAIN_ARENA_USER,
    DOMAIN_CHAT_PERSONA,
    DOMAIN_FINEWEB2,
    DOMAIN_NAMES,
    DOMAIN_WIKIMEDIA,
    NUM_CORPUS_DOMAINS,
)

# Target domain mixture weights
FULL_TRACK_WEIGHTS: tuple[float, ...] = (
    0.38,  # fineweb2
    0.30,  # chat_persona
    0.17,  # wikimedia
    0.10,  # arena_user
    0.05,  # aozora_modern
)
PERMISSIVE_TRACK_WEIGHTS: tuple[float, ...] = (
    0.72,  # fineweb2
    0.00,  # chat_persona (excluded: CC-BY-SA)
    0.00,  # wikimedia (excluded: CC-BY-SA)
    0.20,  # arena_user
    0.08,  # aozora_modern
)


@dataclass(frozen=True)
class CuratedRule:
    prev2: str
    prev1: str
    target: str
    target_reading: str
    rank_in_rule: int

    @property
    def order(self) -> int:
        return 3 if self.prev2 else 2

    @property
    def context_key(self) -> str:
        return f"{self.prev2}{self.prev1}" if self.prev2 else self.prev1


@dataclass(frozen=True)
class ScoredNgramRecord:
    order: int  # 2 or 3
    context_key: str
    prev2: str
    prev1: str
    target: str
    target_reading: str
    context_kind: str  # 'bunsetsu' | 'stem' | 'intra' | 'curated'
    weighted_count: float
    doc_freq: int
    cond_prob: float
    pmi: float
    lift_over_bigram: float
    score: float
    quantized_score: int  # 1..4095 (12-bit)
    rank: int  # 1..K within context_key
    sources: tuple[str, ...]


@dataclass(frozen=True)
class ScoringConfig:
    effective_scale: float = 10_000_000.0
    dirichlet_prior: float = 5.0
    abs_discount: float = 0.5
    pmi_weight: float = 0.32
    pmi_floor: float = 1.0
    pmi_cap: float = 4.0
    entropy_penalty_weight: float = 0.35
    trigram_order_bonus: float = 0.92  # -ln(0.4) Stupid-Backoff bonus
    curated_order_bonus: float = 2.20
    min_bigram_doc_freq: int = 6
    min_wikimedia_only_doc_freq: int = 15
    min_chat_bigram_doc_freq: int = 4
    min_trigram_doc_freq: int = 4
    min_bigram_cond_prob: float = 0.015
    min_trigram_cond_prob: float = 0.045
    min_trigram_lift: float = 1.8
    max_candidates_per_key: int = 8
    max_variants_per_reading: int = 2
    max_total_bigrams: int = 65_000
    max_total_trigrams: int = 35_000
    min_particle_punct_doc_freq: int = 10
    min_particle_punct_cond_prob: float = 0.08
    max_particle_punct_per_key: int = 4
    max_total_particle_punct: int = 24_000


DEFAULT_CURATED_PARTICLE_PUNCT_RULES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("お疲れ様です", ("。", "！", "、")),
    ("お疲れ様でした", ("。", "！", "、")),
    ("ありがとうございます", ("。", "！", "、")),
    ("ありがとうございました", ("。", "！", "、")),
    ("おはようございます", ("。", "！", "、")),
    ("こんにちは", ("。", "！", "、")),
    ("こんばんは", ("。", "！", "、")),
    ("よろしくお願いします", ("。", "！", "、")),
    ("よろしくお願いいたします", ("。", "、")),
    ("お願いします", ("。", "！", "、")),
    ("お願いいたします", ("。", "、")),
    ("ご確認ください", ("。", "、")),
    ("ご査収ください", ("。", "、")),
    ("ご了承ください", ("。", "、")),
    ("申し訳ございません", ("。", "、")),
    ("申し訳ありません", ("。", "、")),
    ("すみません", ("。", "、", "！")),
    ("失礼いたします", ("。", "、")),
    ("失礼します", ("。", "！", "、")),
    ("いかがでしょうか", ("？", "。")),
    ("よろしいでしょうか", ("？", "。")),
    ("いただけますでしょうか", ("？", "。")),
    ("でしょうか", ("？", "。")),
    ("ですか", ("？", "。")),
    ("ますか", ("？", "。")),
    ("思います", ("。", "、")),
    ("思いました", ("。", "、")),
    ("あります", ("。", "、")),
    ("ありました", ("。", "、")),
    ("ありません", ("。", "、")),
    ("なります", ("。", "、")),
    ("なりました", ("。", "、")),
    ("いたします", ("。", "、")),
    ("いたしました", ("。", "、")),
    ("ございます", ("。", "！", "、")),
    ("ございました", ("。", "！", "、")),
    ("ください", ("。", "、", "！")),
    ("です", ("。", "、", "！", "？")),
    ("でした", ("。", "、", "！")),
    ("ます", ("。", "、")),
    ("ました", ("。", "、", "！")),
    ("ません", ("。", "、")),
    ("しかし", ("、",)),
    ("また", ("、",)),
    ("そのため", ("、",)),
    ("したがって", ("、",)),
    ("ちなみに", ("、",)),
    ("なお", ("、",)),
    ("ただ", ("、",)),
    ("ただし", ("、",)),
    ("ところで", ("、",)),
    ("とりあえず", ("、",)),
    ("まずは", ("、",)),
    ("つきましては", ("、",)),
    ("恐れ入りますが", ("、",)),
    ("恐縮ですが", ("、",)),
    ("お忙しいところ", ("、",)),
    ("申し訳ございませんが", ("、",)),
    ("申し訳ありませんが", ("、",)),
    ("すみませんが", ("、",)),
    ("今日は", ("、",)),
    ("昨日は", ("、",)),
    ("明日は", ("、",)),
)


def load_curated_rules(
    paths: Iterable[Path],
    chunker: PhraseletChunker | None = None,
) -> list[CuratedRule]:
    """Parse 3-column (`prev2\\tprev1\\tcand1,cand2`) or 2-column (`prev1\\tcands`) TSV files."""
    local_chunker = chunker or PhraseletChunker()
    rules: list[CuratedRule] = []
    seen: set[tuple[str, str, str]] = set()

    for path in sorted(paths):
        if not path.is_file():
            continue
        with path.open("r", encoding="utf-8") as fh:
            for line_no, raw_line in enumerate(fh, start=1):
                stripped = raw_line.strip()
                if not stripped or stripped.startswith("#"):
                    continue
                cols = raw_line.rstrip("\r\n").split("\t")
                if len(cols) == 3:
                    raw_p2, raw_p1, raw_cands = cols
                    prev2 = "" if raw_p2.strip() in ("", "-") else normalize_text(raw_p2)
                    prev1 = normalize_text(raw_p1)
                elif len(cols) == 2:
                    prev2 = ""
                    prev1 = normalize_text(cols[0])
                    raw_cands = cols[1]
                else:
                    raise ValueError(f"Invalid curated TSV column count at {path}:{line_no}")

                if not prev1:
                    raise ValueError(f"Empty prev1 trigger at {path}:{line_no}")

                for rank_idx, raw_cand in enumerate(raw_cands.split(",")):
                    cand = normalize_text(raw_cand)
                    if not cand:
                        continue
                    ctx_key = f"{prev2}{prev1}"
                    if cand == ctx_key or cand == prev1:
                        continue
                    if contains_public_blocked_term(ctx_key) or contains_public_blocked_term(cand):
                        continue
                    dedup_key = (prev2, prev1, cand)
                    if dedup_key in seen:
                        continue
                    seen.add(dedup_key)
                    toks = local_chunker.tokenize(cand)
                    reading = "".join(m.reading for m in toks) if toks else katakana_to_hiragana(cand)
                    rules.append(
                        CuratedRule(
                            prev2=prev2,
                            prev1=prev1,
                            target=cand,
                            target_reading=reading,
                            rank_in_rule=rank_idx,
                        )
                    )
    return rules


def _active_normalized_weights(
    raw_weights: tuple[float, ...],
    domain_totals: list[int],
) -> list[float]:
    active = [
        raw_weights[d] if domain_totals[d] > 0 else 0.0
        for d in range(NUM_CORPUS_DOMAINS)
    ]
    s = sum(active)
    if s <= 0:
        return [0.0] * NUM_CORPUS_DOMAINS
    return [w / s for w in active]


def score_track(
    agg: InMemoryNgramAggregator,
    curated_rules: list[CuratedRule],
    *,
    permissive_only: bool,
    cfg: ScoringConfig = ScoringConfig(),
) -> tuple[list[ScoredNgramRecord], list[ScoredNgramRecord]]:
    """Compute domain-normalized mixture scores, prune redundant trigrams, and quantize to 12-bit."""
    raw_weights = PERMISSIVE_TRACK_WEIGHTS if permissive_only else FULL_TRACK_WEIGHTS
    allowed_domains = [d for d in range(NUM_CORPUS_DOMAINS) if raw_weights[d] > 0]

    bi_weights = _active_normalized_weights(raw_weights, agg.bigram_domain_totals)
    tri_weights = _active_normalized_weights(raw_weights, agg.trigram_domain_totals)
    bi_has_corpus = sum(bi_weights) > 0
    tri_has_corpus = sum(tri_weights) > 0

    vocab = agg.vocab

    # Pass 1: Accumulate mixture joint probabilities P_mix(x, y), context marginals P_mix(x),
    # target marginals P_mix(y), and target context-diversity counts for entropy penalty.
    bi_ctx_prob: dict[str, float] = defaultdict(float)
    bi_tgt_prob: dict[str, float] = defaultdict(float)
    bi_tgt_ctx_counts: dict[str, list[float]] = defaultdict(list)
    bi_candidates_raw: list[tuple[str, str, str, str, float, int, tuple[str, ...]]] = []

    tri_ctx_prob: dict[tuple[str, str], float] = defaultdict(float)
    tri_tgt_prob: dict[str, float] = defaultdict(float)
    tri_candidates_raw: list[tuple[str, str, str, str, str, float, int, tuple[str, ...]]] = []

    for (p2_id, p1_id, tgt_id), acc in agg.edges.items():
        df = acc.doc_freq_permissive if permissive_only else acc.doc_freq_full
        if df <= 0:
            continue

        p1 = vocab.resolve(p1_id)
        tgt = vocab.resolve(tgt_id)
        if not p1 or not tgt or p1 == tgt:
            continue

        if p2_id == 0:
            if not bi_has_corpus:
                continue
            chat_only_ok = (not permissive_only) and (
                acc.domain_counts[DOMAIN_CHAT_PERSONA] >= cfg.min_chat_bigram_doc_freq
                and df >= cfg.min_chat_bigram_doc_freq
            )
            if df < cfg.min_bigram_doc_freq and not chat_only_ok:
                continue
            # Require higher document support for entries observed solely in Wikipedia encyclopedia text
            if (
                not permissive_only
                and acc.source_mask == (1 << DOMAIN_WIKIMEDIA)
                and df < cfg.min_wikimedia_only_doc_freq
            ):
                continue

            p_xy = 0.0
            srcs: list[str] = []
            for d in allowed_domains:
                c_d = acc.domain_counts[d]
                if c_d > 0 and agg.bigram_domain_totals[d] > 0:
                    p_xy += bi_weights[d] * (c_d / agg.bigram_domain_totals[d])
                    srcs.append(DOMAIN_NAMES[d])
            if p_xy <= 0.0:
                continue

            bi_ctx_prob[p1] += p_xy
            bi_tgt_prob[tgt] += p_xy
            bi_tgt_ctx_counts[tgt].append(p_xy)
            reading = vocab.resolve(acc.reading_id) or tgt
            kind = KIND_CODE_TO_NAME.get(acc.kind_code, "bunsetsu")
            bi_candidates_raw.append((p1, tgt, reading, kind, p_xy, df, tuple(srcs)))
        else:
            if not tri_has_corpus:
                continue
            if df < cfg.min_trigram_doc_freq:
                continue
            if (
                not permissive_only
                and acc.source_mask == (1 << DOMAIN_WIKIMEDIA)
                and df < cfg.min_wikimedia_only_doc_freq
            ):
                continue
            p2 = vocab.resolve(p2_id)
            ctx_concat = f"{p2}{p1}"
            if not p2 or tgt == ctx_concat:
                continue

            p_xy = 0.0
            srcs = []
            for d in allowed_domains:
                c_d = acc.domain_counts[d]
                if c_d > 0 and agg.trigram_domain_totals[d] > 0:
                    p_xy += tri_weights[d] * (c_d / agg.trigram_domain_totals[d])
                    srcs.append(DOMAIN_NAMES[d])
            if p_xy <= 0.0:
                continue

            tri_ctx_prob[(p2, p1)] += p_xy
            tri_tgt_prob[tgt] += p_xy
            reading = vocab.resolve(acc.reading_id) or tgt
            kind = KIND_CODE_TO_NAME.get(acc.kind_code, "bunsetsu")
            tri_candidates_raw.append((p2, p1, tgt, reading, kind, p_xy, df, tuple(srcs)))

    # Normalize target context entropy H_norm(y) in [0, 1]
    max_entropy = math.log(max(len(bi_ctx_prob), 2))
    tgt_h_norm: dict[str, float] = {}
    for tgt, dist in bi_tgt_ctx_counts.items():
        tot = bi_tgt_prob[tgt]
        if tot <= 0 or len(dist) <= 1:
            tgt_h_norm[tgt] = 0.0
            continue
        h = -sum((p / tot) * math.log(p / tot) for p in dist if p > 0)
        tgt_h_norm[tgt] = min(1.0, h / max_entropy)

    # Pass 2: Score Bigrams
    n_eff = cfg.effective_scale
    bi_by_ctx: dict[str, list[tuple[float, str, str, str, float, int, float, float, tuple[str, ...]]]] = defaultdict(list)
    # Lookup map for bigram conditional probabilities & top-3 sets used by trigram lift pruning
    bigram_cond_lookup: dict[tuple[str, str], float] = {}

    total_bi_mass = sum(bi_ctx_prob.values()) or 1.0
    for p1, tgt, reading, kind, p_xy, df, srcs in bi_candidates_raw:
        p_x = bi_ctx_prob[p1]
        p_y = bi_tgt_prob[tgt] / total_bi_mass
        eff_xy = n_eff * p_xy
        eff_x = n_eff * p_x
        cond_prob = max(eff_xy - cfg.abs_discount, 0.0) / (eff_x + cfg.dirichlet_prior)
        if cond_prob < cfg.min_bigram_cond_prob:
            continue

        pmi = math.log(max(p_xy / max(p_x * p_y, 1e-15), 1e-12))
        pmi_boost = cfg.pmi_weight * min(max(pmi - cfg.pmi_floor, 0.0), cfg.pmi_cap)
        h_pen = cfg.entropy_penalty_weight * tgt_h_norm.get(tgt, 0.0)
        raw_score = math.log(max(cond_prob, 1e-9)) + pmi_boost - h_pen

        bigram_cond_lookup[(p1, tgt)] = cond_prob
        bi_by_ctx[p1].append((raw_score, tgt, reading, kind, eff_xy, df, cond_prob, pmi, srcs))

    # Determine top-3 targets per bigram key (for trigram rank-promotion check)
    bigram_top3: dict[str, set[str]] = {}
    for p1, items in bi_by_ctx.items():
        items.sort(key=lambda r: r[0], reverse=True)
        bigram_top3[p1] = {r[1] for r in items[:3]}

    # Pass 3: Score Trigrams with Information-Gain (Lift) Pruning
    tri_by_ctx: dict[
        tuple[str, str],
        list[tuple[float, str, str, str, float, int, float, float, float, tuple[str, ...]]],
    ] = defaultdict(list)
    total_tri_mass = sum(tri_ctx_prob.values()) or 1.0

    for p2, p1, tgt, reading, kind, p_xy, df, srcs in tri_candidates_raw:
        p_x = tri_ctx_prob[(p2, p1)]
        p_y = (tri_tgt_prob[tgt] / total_tri_mass) if tri_tgt_prob[tgt] > 0 else 1e-9
        eff_xy = n_eff * p_xy
        eff_x = n_eff * p_x
        cond_prob = max(eff_xy - cfg.abs_discount, 0.0) / (eff_x + cfg.dirichlet_prior)
        if cond_prob < cfg.min_trigram_cond_prob:
            continue

        base_bi_prob = bigram_cond_lookup.get((p1, tgt), 0.0)
        lift = (cond_prob / base_bi_prob) if base_bi_prob > 1e-6 else 10.0
        in_bi_top3 = tgt in bigram_top3.get(p1, set())
        if lift < cfg.min_trigram_lift and in_bi_top3:
            continue

        pmi = math.log(max(p_xy / max(p_x * p_y, 1e-15), 1e-12))
        pmi_boost = cfg.pmi_weight * min(max(pmi - cfg.pmi_floor, 0.0), cfg.pmi_cap)
        h_pen = cfg.entropy_penalty_weight * tgt_h_norm.get(tgt, 0.0)
        raw_score = (
            math.log(max(cond_prob, 1e-9))
            + pmi_boost
            - h_pen
            + cfg.trigram_order_bonus
        )
        tri_by_ctx[(p2, p1)].append(
            (raw_score, tgt, reading, kind, eff_xy, df, cond_prob, pmi, min(lift, 99.9), srcs)
        )

    # Pass 4: Merge Curated Rules (always preserved at top priority with curated_order_bonus)
    curated_bi: dict[str, list[CuratedRule]] = defaultdict(list)
    curated_tri: dict[tuple[str, str], list[CuratedRule]] = defaultdict(list)
    for rule in curated_rules:
        if rule.order == 2:
            curated_bi[rule.prev1].append(rule)
        else:
            curated_tri[(rule.prev2, rule.prev1)].append(rule)

    # Collect unquantized finalists for global budget & monotonic quantization
    unquantized_bi: list[ScoredNgramRecord] = []
    all_bi_keys = set(bi_by_ctx.keys()) | set(curated_bi.keys())
    for p1 in all_bi_keys:
        merged_targets: dict[str, ScoredNgramRecord] = {}
        # Curated first
        for c_rule in curated_bi.get(p1, ()):
            c_score = cfg.curated_order_bonus - 0.08 * c_rule.rank_in_rule
            existing_tuple = next((x for x in bi_by_ctx.get(p1, ()) if x[1] == c_rule.target), None)
            srcs = tuple(sorted(set((existing_tuple[8] if existing_tuple else ()) + ("curated",))))
            df = existing_tuple[5] if existing_tuple else 0
            w_cnt = existing_tuple[4] if existing_tuple else 100.0
            c_prob = existing_tuple[6] if existing_tuple else 1.0
            pmi_val = existing_tuple[7] if existing_tuple else 4.0
            merged_targets[c_rule.target] = ScoredNgramRecord(
                order=2,
                context_key=p1,
                prev2="",
                prev1=p1,
                target=c_rule.target,
                target_reading=c_rule.target_reading,
                context_kind="curated",
                weighted_count=w_cnt,
                doc_freq=df,
                cond_prob=c_prob,
                pmi=pmi_val,
                lift_over_bigram=1.0,
                score=c_score,
                quantized_score=0,
                rank=0,
                sources=srcs,
            )
        # Statistical bigrams
        for raw_score, tgt, reading, kind, eff_xy, df, cond_prob, pmi_val, srcs in bi_by_ctx.get(p1, ()):
            if tgt in merged_targets:
                continue
            merged_targets[tgt] = ScoredNgramRecord(
                order=2,
                context_key=p1,
                prev2="",
                prev1=p1,
                target=tgt,
                target_reading=reading,
                context_kind=kind,
                weighted_count=eff_xy,
                doc_freq=df,
                cond_prob=cond_prob,
                pmi=pmi_val,
                lift_over_bigram=1.0,
                score=raw_score,
                quantized_score=0,
                rank=0,
                sources=srcs,
            )

        selected = _select_diverse_top_k(
            list(merged_targets.values()),
            max_k=cfg.max_candidates_per_key,
            max_per_reading=cfg.max_variants_per_reading,
        )
        unquantized_bi.extend(selected)

    unquantized_tri: list[ScoredNgramRecord] = []
    all_tri_keys = set(tri_by_ctx.keys()) | set(curated_tri.keys())
    for (p2, p1) in all_tri_keys:
        ctx_key = f"{p2}{p1}"
        merged_targets = {}
        for c_rule in curated_tri.get((p2, p1), ()):
            c_score = cfg.curated_order_bonus + 0.30 - 0.08 * c_rule.rank_in_rule
            existing_tri = next(
                (x for x in tri_by_ctx.get((p2, p1), ()) if x[1] == c_rule.target), None
            )
            srcs = tuple(sorted(set((existing_tri[9] if existing_tri else ()) + ("curated",))))
            merged_targets[c_rule.target] = ScoredNgramRecord(
                order=3,
                context_key=ctx_key,
                prev2=p2,
                prev1=p1,
                target=c_rule.target,
                target_reading=c_rule.target_reading,
                context_kind="curated",
                weighted_count=existing_tri[4] if existing_tri else 100.0,
                doc_freq=existing_tri[5] if existing_tri else 0,
                cond_prob=existing_tri[6] if existing_tri else 1.0,
                pmi=existing_tri[7] if existing_tri else 4.0,
                lift_over_bigram=existing_tri[8] if existing_tri else 5.0,
                score=c_score,
                quantized_score=0,
                rank=0,
                sources=srcs,
            )
        for raw_score, tgt, reading, kind, eff_xy, df, cond_prob, pmi_val, lift, srcs in tri_by_ctx.get((p2, p1), ()):
            if tgt in merged_targets:
                continue
            merged_targets[tgt] = ScoredNgramRecord(
                order=3,
                context_key=ctx_key,
                prev2=p2,
                prev1=p1,
                target=tgt,
                target_reading=reading,
                context_kind=kind,
                weighted_count=eff_xy,
                doc_freq=df,
                cond_prob=cond_prob,
                pmi=pmi_val,
                lift_over_bigram=lift,
                score=raw_score,
                quantized_score=0,
                rank=0,
                sources=srcs,
            )
        selected = _select_diverse_top_k(
            list(merged_targets.values()),
            max_k=cfg.max_candidates_per_key,
            max_per_reading=cfg.max_variants_per_reading,
        )
        unquantized_tri.extend(selected)

    # Enforce global size budgets (keeping all curated entries + top-weighted/scored statistical entries)
    unquantized_bi = _trim_to_budget(unquantized_bi, cfg.max_total_bigrams)
    unquantized_tri = _trim_to_budget(unquantized_tri, cfg.max_total_trigrams)

    # Jointly quantize `score` onto 1..4095 so Bigram, Trigram, and Curated share one monotonic scale
    all_scores = [r.score for r in unquantized_bi] + [r.score for r in unquantized_tri]
    s_min = min(all_scores) if all_scores else -6.0
    s_max = max(all_scores) if all_scores else 3.0
    span = max(s_max - s_min, 1e-6)

    def _finalize(records: list[ScoredNgramRecord]) -> list[ScoredNgramRecord]:
        by_key: dict[str, list[ScoredNgramRecord]] = defaultdict(list)
        for rec in records:
            by_key[rec.context_key].append(rec)

        final_out: list[ScoredNgramRecord] = []
        # Sort context keys by UTF-8 unsigned byte order (= Unicode code point order)
        for ctx_key in sorted(by_key.keys(), key=lambda s: s.encode("utf-8")):
            group = sorted(
                by_key[ctx_key],
                key=lambda r: (-r.score, r.target.encode("utf-8")),
            )
            prev_q = 4096
            for rank_idx, rec in enumerate(group, start=1):
                norm01 = min(max((rec.score - s_min) / span, 0.0), 1.0)
                q = int(round(1 + norm01 * 4094))
                q = min(max(q, 1), 4095)
                # Preserve strict non-increasing quantized order within the same key
                if q > prev_q:
                    q = prev_q
                prev_q = q
                final_out.append(
                    ScoredNgramRecord(
                        order=rec.order,
                        context_key=rec.context_key,
                        prev2=rec.prev2,
                        prev1=rec.prev1,
                        target=rec.target,
                        target_reading=rec.target_reading,
                        context_kind=rec.context_kind,
                        weighted_count=round(rec.weighted_count, 3),
                        doc_freq=rec.doc_freq,
                        cond_prob=round(rec.cond_prob, 5),
                        pmi=round(rec.pmi, 4),
                        lift_over_bigram=round(rec.lift_over_bigram, 3),
                        score=round(rec.score, 4),
                        quantized_score=q,
                        rank=rank_idx,
                        sources=rec.sources,
                    )
                )
        return final_out

    return _finalize(unquantized_bi), _finalize(unquantized_tri)


def _select_diverse_top_k(
    candidates: list[ScoredNgramRecord],
    *,
    max_k: int,
    max_per_reading: int,
) -> list[ScoredNgramRecord]:
    ordered = sorted(candidates, key=lambda r: (-r.score, r.target.encode("utf-8")))
    selected: list[ScoredNgramRecord] = []
    reading_counts: dict[str, int] = defaultdict(int)
    for rec in ordered:
        r_key = rec.target_reading or rec.target
        if reading_counts[r_key] >= max_per_reading:
            continue
        reading_counts[r_key] += 1
        selected.append(rec)
        if len(selected) >= max_k:
            break
    return selected


def _trim_to_budget(records: list[ScoredNgramRecord], budget: int) -> list[ScoredNgramRecord]:
    if len(records) <= budget:
        return records
    curated = [r for r in records if r.context_kind == "curated"]
    statistical = [r for r in records if r.context_kind != "curated"]
    remaining = max(budget - len(curated), 0)
    # Prioritize keys with both strong occurrence mass and high score
    statistical.sort(
        key=lambda r: (math.log1p(max(r.weighted_count, 0.0)) * 0.5 + r.score),
        reverse=True,
    )
    return curated + statistical[:remaining]


def score_particle_punct_track(
    agg: InMemoryNgramAggregator,
    *,
    permissive_only: bool,
    cfg: ScoringConfig = ScoringConfig(),
) -> list[ScoredNgramRecord]:
    """Score domain-normalized `stem -> particle` and `clause/predicate -> punctuation` transitions."""
    raw_weights = PERMISSIVE_TRACK_WEIGHTS if permissive_only else FULL_TRACK_WEIGHTS
    allowed_domains = [d for d in range(NUM_CORPUS_DOMAINS) if raw_weights[d] > 0]
    pp_weights = _active_normalized_weights(raw_weights, agg.particle_punct_domain_totals)
    has_corpus = sum(pp_weights) > 0
    vocab = agg.vocab

    ctx_prob: dict[str, float] = defaultdict(float)
    raw_rows: list[tuple[str, str, str, float, int, tuple[str, ...]]] = []

    if has_corpus:
        for (p1_id, tgt_id), acc in agg.particle_punct_edges.items():
            df = acc.doc_freq_permissive if permissive_only else acc.doc_freq_full
            if df < cfg.min_particle_punct_doc_freq:
                continue
            if (
                not permissive_only
                and acc.source_mask == (1 << DOMAIN_WIKIMEDIA)
                and df < max(cfg.min_wikimedia_only_doc_freq, cfg.min_particle_punct_doc_freq * 2)
            ):
                continue
            p1 = vocab.resolve(p1_id)
            tgt = vocab.resolve(tgt_id)
            if not p1 or not tgt or p1 == tgt:
                continue

            p_xy = 0.0
            srcs: list[str] = []
            for d in allowed_domains:
                c_d = acc.domain_counts[d]
                if c_d > 0 and agg.particle_punct_domain_totals[d] > 0:
                    p_xy += pp_weights[d] * (c_d / agg.particle_punct_domain_totals[d])
                    srcs.append(DOMAIN_NAMES[d])
            if p_xy <= 0.0:
                continue

            ctx_prob[p1] += p_xy
            reading = vocab.resolve(acc.reading_id) or tgt
            raw_rows.append((p1, tgt, reading, p_xy, df, tuple(srcs)))

    n_eff = cfg.effective_scale
    by_ctx: dict[str, dict[str, ScoredNgramRecord]] = defaultdict(dict)

    for p1, tgt, reading, p_xy, df, srcs in raw_rows:
        p_x = ctx_prob[p1]
        eff_xy = n_eff * p_xy
        eff_x = n_eff * p_x
        cond_prob = max(eff_xy - cfg.abs_discount, 0.0) / (eff_x + cfg.dirichlet_prior)
        if cond_prob < cfg.min_particle_punct_cond_prob:
            continue
        q_score = int(round(1350 + min(cond_prob / 0.70, 1.0) * 1700))
        q_score = min(max(q_score, 1350), 3050)
        by_ctx[p1][tgt] = ScoredNgramRecord(
            order=2,
            context_key=p1,
            prev2="",
            prev1=p1,
            target=tgt,
            target_reading=reading,
            context_kind="particle_punct",
            weighted_count=round(eff_xy, 3),
            doc_freq=df,
            cond_prob=round(cond_prob, 5),
            pmi=0.0,
            lift_over_bigram=1.0,
            score=round(math.log(max(cond_prob, 1e-6)), 4),
            quantized_score=q_score,
            rank=0,
            sources=srcs,
        )

    # Overlay deterministic curated particle/punctuation rules (e.g., sentence-ending polite predicates)
    for key_str, punct_targets in DEFAULT_CURATED_PARTICLE_PUNCT_RULES:
        for rank_idx, pt in enumerate(punct_targets):
            existing = by_ctx[key_str].get(pt)
            srcs = tuple(sorted(set((existing.sources if existing else ()) + ("curated",))))
            q_cur = max(3100 - rank_idx * 90, existing.quantized_score if existing else 0)
            by_ctx[key_str][pt] = ScoredNgramRecord(
                order=2,
                context_key=key_str,
                prev2="",
                prev1=key_str,
                target=pt,
                target_reading=pt,
                context_kind="particle_punct",
                weighted_count=existing.weighted_count if existing else 100.0,
                doc_freq=existing.doc_freq if existing else 0,
                cond_prob=existing.cond_prob if existing else 1.0,
                pmi=0.0,
                lift_over_bigram=1.0,
                score=round(1.5 - rank_idx * 0.1, 4),
                quantized_score=min(q_cur, 3100),
                rank=0,
                sources=srcs,
            )

    candidates_all: list[ScoredNgramRecord] = []
    for p1, target_map in by_ctx.items():
        top_items = sorted(
            target_map.values(),
            key=lambda r: (-r.quantized_score, -r.cond_prob, r.target.encode("utf-8")),
        )[: cfg.max_particle_punct_per_key]
        candidates_all.extend(top_items)

    # Trim to global budget while preserving curated entries and highest-mass nouns/predicates
    if len(candidates_all) > cfg.max_total_particle_punct:
        curated_pp = [r for r in candidates_all if "curated" in r.sources]
        stat_pp = [r for r in candidates_all if "curated" not in r.sources]
        rem = max(cfg.max_total_particle_punct - len(curated_pp), 0)
        stat_pp.sort(
            key=lambda r: (math.log1p(max(r.weighted_count, 0.0)) * 0.65 + r.cond_prob * 2.0),
            reverse=True,
        )
        candidates_all = curated_pp + stat_pp[:rem]

    grouped_final: dict[str, list[ScoredNgramRecord]] = defaultdict(list)
    for rec in candidates_all:
        grouped_final[rec.context_key].append(rec)

    final_out: list[ScoredNgramRecord] = []
    for ctx_key in sorted(grouped_final.keys(), key=lambda s: s.encode("utf-8")):
        ordered = sorted(
            grouped_final[ctx_key],
            key=lambda r: (-r.quantized_score, -r.cond_prob, r.target.encode("utf-8")),
        )
        for rank_idx, rec in enumerate(ordered, start=1):
            final_out.append(
                ScoredNgramRecord(
                    order=rec.order,
                    context_key=rec.context_key,
                    prev2=rec.prev2,
                    prev1=rec.prev1,
                    target=rec.target,
                    target_reading=rec.target_reading,
                    context_kind="particle_punct",
                    weighted_count=rec.weighted_count,
                    doc_freq=rec.doc_freq,
                    cond_prob=rec.cond_prob,
                    pmi=rec.pmi,
                    lift_over_bigram=rec.lift_over_bigram,
                    score=rec.score,
                    quantized_score=rec.quantized_score,
                    rank=rank_idx,
                    sources=rec.sources,
                )
            )
    return final_out
