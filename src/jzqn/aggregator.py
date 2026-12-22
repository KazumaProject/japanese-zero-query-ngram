"""Bounded-RAM in-memory Bigram & Trigram transition aggregator with periodic singleton pruning."""

from __future__ import annotations

from jzqn.chunker import ExtractedTransition
from jzqn.sources import NUM_CORPUS_DOMAINS, PERMISSIVE_DOMAIN_MASK

KIND_CODE_TO_NAME: dict[int, str] = {
    0: "stem",
    1: "intra",
    2: "bunsetsu",
    3: "curated",
    4: "particle_punct",
}
KIND_NAME_TO_CODE: dict[str, int] = {v: k for k, v in KIND_CODE_TO_NAME.items()}


class VocabInterner:
    """Compact integer interner mapping unique strings to 0-based `int` IDs."""

    def __init__(self) -> None:
        self._str_to_id: dict[str, int] = {"": 0}
        self._id_to_str: list[str] = [""]

    def intern(self, text: str) -> int:
        existing = self._str_to_id.get(text)
        if existing is not None:
            return existing
        idx = len(self._id_to_str)
        self._str_to_id[text] = idx
        self._id_to_str.append(text)
        return idx

    def resolve(self, idx: int) -> str:
        return self._id_to_str[idx]

    def __len__(self) -> int:
        return len(self._id_to_str)


class EdgeAccumulator:
    """Compact per-transition statistics across domains with exact independent document counts."""

    __slots__ = (
        "domain_counts",
        "doc_freq_full",
        "doc_freq_permissive",
        "last_doc_uid",
        "reading_id",
        "kind_code",
        "source_mask",
    )

    def __init__(self, reading_id: int, kind_code: int) -> None:
        self.domain_counts: list[int] = [0] * NUM_CORPUS_DOMAINS
        self.doc_freq_full: int = 0
        self.doc_freq_permissive: int = 0
        self.last_doc_uid: int = -1
        self.reading_id: int = reading_id
        self.kind_code: int = kind_code
        self.source_mask: int = 0

    def observe(self, domain_id: int, doc_uid: int, kind_code: int) -> None:
        self.domain_counts[domain_id] += 1
        bit = 1 << domain_id
        self.source_mask |= bit
        if kind_code > self.kind_code:
            self.kind_code = kind_code
        if doc_uid != self.last_doc_uid:
            self.last_doc_uid = doc_uid
            self.doc_freq_full += 1
            if bit & PERMISSIVE_DOMAIN_MASK:
                self.doc_freq_permissive += 1


class InMemoryNgramAggregator:
    """Aggregates Bigram and Trigram transitions in bounded RAM (`< 2.5 GB`).

    When unique transition keys reach `max_active_edges`, single-document noise
    (`doc_freq_full <= 1`) is swept immediately so memory stays flat across long streams.
    """

    def __init__(self, *, max_active_edges: int = 2_200_000) -> None:
        self.max_active_edges = max_active_edges
        self.vocab = VocabInterner()
        # Key: (prev2_id, prev1_id, target_id) -> EdgeAccumulator
        self.edges: dict[tuple[int, int, int], EdgeAccumulator] = {}
        # Per-domain total transitions observed (never decremented by pruning, preserving true P_d scale)
        self.bigram_domain_totals: list[int] = [0] * NUM_CORPUS_DOMAINS
        self.trigram_domain_totals: list[int] = [0] * NUM_CORPUS_DOMAINS
        # Separate accumulator for grammatical particle & punctuation edges so content-word
        # marginals/entropy remain 100% isolated.
        self.particle_punct_edges: dict[tuple[int, int], EdgeAccumulator] = {}
        self.particle_punct_domain_totals: list[int] = [0] * NUM_CORPUS_DOMAINS
        self.prune_sweeps: int = 0
        self.pruned_singletons: int = 0

    def observe_document_transitions(
        self,
        domain_id: int,
        doc_uid: int,
        transitions: list[ExtractedTransition],
    ) -> None:
        intern = self.vocab.intern
        edges = self.edges
        for tr in transitions:
            p2_id = intern(tr.prev2) if tr.prev2 else 0
            p1_id = intern(tr.prev1)
            tgt_id = intern(tr.target)
            read_id = intern(tr.target_reading)
            kind_code = KIND_NAME_TO_CODE.get(tr.context_kind, 0)

            if p2_id == 0:
                self.bigram_domain_totals[domain_id] += 1
            else:
                self.trigram_domain_totals[domain_id] += 1

            key = (p2_id, p1_id, tgt_id)
            acc = edges.get(key)
            if acc is None:
                acc = EdgeAccumulator(read_id, kind_code)
                edges[key] = acc
            acc.observe(domain_id, doc_uid, kind_code)

        if len(edges) >= self.max_active_edges:
            self.sweep_singletons()

    def observe_particle_punct_transitions(
        self,
        domain_id: int,
        doc_uid: int,
        transitions: list[ExtractedTransition],
    ) -> None:
        intern = self.vocab.intern
        pp_edges = self.particle_punct_edges
        pp_kind = KIND_NAME_TO_CODE["particle_punct"]
        for tr in transitions:
            p1_id = intern(tr.prev1)
            tgt_id = intern(tr.target)
            read_id = intern(tr.target_reading)
            self.particle_punct_domain_totals[domain_id] += 1
            key = (p1_id, tgt_id)
            acc = pp_edges.get(key)
            if acc is None:
                acc = EdgeAccumulator(read_id, pp_kind)
                pp_edges[key] = acc
            acc.observe(domain_id, doc_uid, pp_kind)

        if len(pp_edges) >= 900_000:
            to_del = [k for k, acc in pp_edges.items() if acc.doc_freq_full <= 1]
            for k in to_del:
                del pp_edges[k]

    def sweep_singletons(self, max_df_to_drop: int = 1) -> int:
        """Drop low-document-frequency tail entries to bound RAM."""
        to_del = [k for k, acc in self.edges.items() if acc.doc_freq_full <= max_df_to_drop]
        for k in to_del:
            del self.edges[k]
        self.prune_sweeps += 1
        self.pruned_singletons += len(to_del)
        # If still over 85% full after dropping df<=1, escalate once to df<=2
        if max_df_to_drop == 1 and len(self.edges) >= int(self.max_active_edges * 0.85):
            to_del2 = [k for k, acc in self.edges.items() if acc.doc_freq_full <= 2]
            for k in to_del2:
                del self.edges[k]
            self.pruned_singletons += len(to_del2)
            return len(to_del) + len(to_del2)
        return len(to_del)
