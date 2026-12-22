"""Two-tier UniDic 2.1.2 phraselet (extended bunsetsu + intra-bunsetsu split) chunker."""

from __future__ import annotations

import re
from dataclasses import dataclass

import fugashi

from jzqn.normalize import contains_public_blocked_term

# Single-character hiragana functional words prohibited as standalone targets or context keys
_SINGLE_HIRAGANA_RE = re.compile(r"^[\u3041-\u3096]$")
_PURE_HIRAGANA_RE = re.compile(r"^[\u3041-\u3096ー]+$")
_HAS_JA_LETTER_RE = re.compile(r"[\u3041-\u3096\u30a1-\u30fa\u4e00-\u9fff\u3005]")
# Numbers that waste key budget or overlap with dedicated number-suffix zero-query dictionary
_FOUR_PLUS_DIGITS_RE = re.compile(r"\d{4,}")
_PURE_NUMBER_OR_DATE_KEY_RE = re.compile(
    r"^\d+(?:[.,]\d+)?(?:年|月|日|時|分|秒|円|人|個|回|歳|代|万|億|%|％)?[はがをにでのともへからまでより]*$"
)
_FORBIDDEN_CHAR_RE = re.compile(r"[\s「」『』（）()\[\]【】<>＜＞\"'`｜|/\\:;；：…・~〜!！?？。、]")

# Allowed short ASCII tokens even if tagged unknown by MeCab
_ALLOWED_ASCII_TOKENS = frozenset(
    {"QR", "URL", "AI", "IT", "PC", "OS", "SNS", "API", "UI", "UX", "ID", "PDF", "CSV", "USB", "Wi-Fi", "GitHub"}
)

# Multi-morpheme compound postpositions that UniDic splits into particle + verb + te
_COMPOUND_POSTPOSITIONS: tuple[tuple[str, ...], ...] = (
    ("に", "つき", "まし", "て", "は"),
    ("に", "つき", "まし", "て"),
    ("に", "関し", "まし", "て"),
    ("に", "対し", "まし", "て"),
    ("に", "つい", "て", "は"),
    ("に", "つい", "て", "も"),
    ("に", "つい", "て", "の"),
    ("に", "つい", "て"),
    ("に", "関し", "て", "は"),
    ("に", "関し", "て"),
    ("に", "対し", "て", "は"),
    ("に", "対し", "て"),
    ("に", "対し"),
    ("に", "よっ", "て", "は"),
    ("に", "よっ", "て"),
    ("に", "より"),
    ("に", "おい", "て", "は"),
    ("に", "おい", "て"),
    ("に", "おけ", "る"),
    ("と", "し", "て", "は"),
    ("と", "し", "て", "も"),
    ("と", "し", "て", "の"),
    ("と", "し", "て"),
    ("に", "とっ", "て", "は"),
    ("に", "とっ", "て"),
    ("を", "通じ", "て"),
    ("を", "通し", "て"),
    ("を", "めぐっ", "て"),
    ("を", "はじめ"),
    ("に", "かけ", "て"),
    ("に", "わたっ", "て"),
)

_NOMINAL_HEAD_POS1 = frozenset({"名詞", "代名詞", "形状詞"})
_CONTENT_START_POS1 = frozenset({"名詞", "代名詞", "形状詞", "動詞", "形容詞", "副詞", "連体詞", "接続詞", "感動詞"})

# Allowed grammatical case/topic particles and punctuation for Gboard-style post-commit prediction
_ALLOWED_PARTICLE_TARGETS = frozenset(
    {"は", "が", "を", "に", "で", "と", "の", "も", "へ", "や", "から", "まで", "より", "には", "では", "とは", "など", "とか"}
)
_HIRAGANA_PRONOUN_STEMS = frozenset(
    {
        "これ", "それ", "あれ", "どれ", "ここ", "そこ", "あそこ", "どこ",
        "こちら", "そちら", "あちら", "どちら", "だれ", "なに", "いつ",
        "わたし", "ぼく", "みんな", "あなた", "どなた",
    }
)
_SENTENCE_END_PUNCT_MAP: dict[str, str] = {
    "。": "。",
    "？": "？",
    "?": "？",
    "！": "！",
    "!": "！",
}


def katakana_to_hiragana(text: str) -> str:
    """Convert katakana code points (U+30A1..U+30F6) to hiragana."""
    out: list[str] = []
    for ch in text:
        code = ord(ch)
        if 0x30A1 <= code <= 0x30F6:
            out.append(chr(code - 0x60))
        else:
            out.append(ch)
    return "".join(out)


@dataclass(frozen=True)
class Morpheme:
    surface: str
    reading: str
    pos1: str
    pos2: str
    pos3: str
    c_type: str
    c_form: str
    is_unk: bool
    is_compound_particle: bool = False


@dataclass(frozen=True)
class Bunsetsu:
    surface: str
    reading: str
    morphemes: tuple[Morpheme, ...]
    stem_surface: str | None = None
    stem_reading: str | None = None
    particle_surface: str | None = None
    particle_reading: str | None = None
    is_compound_particle_tail: bool = False
    intra_split: tuple[str, str, str, str] | None = None  # (head_surf, head_read, pred_surf, pred_read)

    @property
    def has_unk(self) -> bool:
        return any(m.is_unk and m.surface not in _ALLOWED_ASCII_TOKENS for m in self.morphemes)

    @property
    def has_person_name(self) -> bool:
        return any(m.pos2 == "固有名詞" and m.pos3 == "人名" for m in self.morphemes)


@dataclass(frozen=True)
class ExtractedTransition:
    """One extracted Bigram (prev2 == '') or Trigram (prev2 != '') transition."""

    prev2: str
    prev1: str
    target: str
    target_reading: str
    context_kind: str  # 'bunsetsu' | 'stem' | 'intra'

    @property
    def order(self) -> int:
        return 3 if self.prev2 else 2

    @property
    def context_key(self) -> str:
        return f"{self.prev2}{self.prev1}" if self.prev2 else self.prev1


def _is_incomplete_inflection_tail(m: Morpheme) -> bool:
    """Detect truncated inflected endings such as 'いたし', '思っ', '食べ', 'し', 'ませ'."""
    if m.is_compound_particle:
        return False
    if m.pos1 in ("動詞", "形容詞", "助動詞"):
        form = m.c_form
        # '未然形' alone (e.g., 'ませ', 'やら', 'し') is always incomplete
        if form.startswith("未然形"):
            return True
        # '仮定形' without trailing 'ば' (e.g. 'なけれ', 'すれ') is incomplete
        if form.startswith("仮定形"):
            return True
        # '連用形' at the very end of a target chunk is incomplete for verbs/auxiliaries
        # (e.g., 'いたし', '思っ', '向かっ', 'まし', 'あり', 'し') and adjective sokuonbin ('美味しかっ'),
        # EXCEPT adverbial '〜く' adjective forms ('詳しく', '早く', '多く') and fixed greetings.
        if form.startswith("連用形"):
            if m.surface in ("ありがとう", "めでとう", "おはよう"):
                return False
            if m.pos1 == "形容詞" and m.surface.endswith("く"):
                return False
            return True
    return False


def is_valid_context_key(key: str) -> bool:
    """Validate left-context trigger string."""
    if not key or len(key) > 16:
        return False
    if _SINGLE_HIRAGANA_RE.match(key):
        return False
    if _FORBIDDEN_CHAR_RE.search(key):
        return False
    if not _HAS_JA_LETTER_RE.search(key) and key not in _ALLOWED_ASCII_TOKENS:
        return False
    if _FOUR_PLUS_DIGITS_RE.search(key) or _PURE_NUMBER_OR_DATE_KEY_RE.match(key):
        return False
    if contains_public_blocked_term(key):
        return False
    return True


def is_valid_target_phrase(
    surface: str,
    tail_morpheme: Morpheme | None = None,
    *,
    has_unk: bool = False,
    has_person_name: bool = False,
    max_len: int = 12,
) -> bool:
    """Validate right-hand predicted candidate string."""
    if has_unk or has_person_name:
        return False
    if not surface or len(surface) < 2 or len(surface) > max_len:
        return False
    if _SINGLE_HIRAGANA_RE.match(surface):
        return False
    if _FORBIDDEN_CHAR_RE.search(surface):
        return False
    if not _HAS_JA_LETTER_RE.search(surface):
        return False
    if _FOUR_PLUS_DIGITS_RE.search(surface) or _PURE_NUMBER_OR_DATE_KEY_RE.match(surface):
        return False
    # Reject dangling prefix-only or single-particle strings
    if surface in ("ご", "お", "第", "約", "未", "非"):
        return False
    if tail_morpheme is not None:
        if tail_morpheme.pos1 == "接頭辞":
            return False
        if _is_incomplete_inflection_tail(tail_morpheme):
            return False
    if contains_public_blocked_term(surface):
        return False
    return True


class PhraseletChunker:
    """Segments sentences into extended bunsetsu phraselets and extracts 2/3-gram transitions."""

    def __init__(self) -> None:
        self._tagger = fugashi.Tagger()

    def tokenize(self, sentence: str) -> list[Morpheme]:
        raw: list[Morpheme] = []
        for node in self._tagger(sentence):
            surf = node.surface
            if not surf:
                continue
            feat = node.feature
            pos1 = getattr(feat, "pos1", "*") or "*"
            pos2 = getattr(feat, "pos2", "*") or "*"
            pos3 = getattr(feat, "pos3", "*") or "*"
            c_type = getattr(feat, "cType", "*") or "*"
            c_form = getattr(feat, "cForm", "*") or "*"
            kana = getattr(feat, "kana", "") or ""
            reading = katakana_to_hiragana(kana) if kana and kana != "*" else katakana_to_hiragana(surf)
            raw.append(
                Morpheme(
                    surface=surf,
                    reading=reading,
                    pos1=pos1,
                    pos2=pos2,
                    pos3=pos3,
                    c_type=c_type,
                    c_form=c_form,
                    is_unk=bool(node.is_unk),
                )
            )
        return self._merge_compound_postpositions(raw)

    @staticmethod
    def _merge_compound_postpositions(morphemes: list[Morpheme]) -> list[Morpheme]:
        merged: list[Morpheme] = []
        i = 0
        n = len(morphemes)
        while i < n:
            matched_len = 0
            for pat in _COMPOUND_POSTPOSITIONS:
                plen = len(pat)
                if i + plen <= n and all(morphemes[i + k].surface == pat[k] for k in range(plen)):
                    matched_len = plen
                    break
            if matched_len > 0:
                span = morphemes[i : i + matched_len]
                merged.append(
                    Morpheme(
                        surface="".join(m.surface for m in span),
                        reading="".join(m.reading for m in span),
                        pos1="助詞",
                        pos2="複合助詞",
                        pos3="*",
                        c_type="*",
                        c_form="*",
                        is_unk=False,
                        is_compound_particle=True,
                    )
                )
                i += matched_len
            else:
                merged.append(morphemes[i])
                i += 1
        return merged

    def segment_clauses(self, sentence: str) -> list[list[Bunsetsu]]:
        """Segment a sentence into clauses (reset at quotes/brackets/periods; preserved across '、')."""
        morphemes = self.tokenize(sentence)
        clauses: list[list[Bunsetsu]] = []
        current_clause: list[Bunsetsu] = []
        current_buf: list[Morpheme] = []

        def flush_bunsetsu() -> None:
            if not current_buf:
                return
            current_clause.append(self._build_bunsetsu(current_buf))
            current_buf.clear()

        def flush_clause() -> None:
            flush_bunsetsu()
            if current_clause:
                clauses.append(list(current_clause))
                current_clause.clear()

        for m in morphemes:
            if m.pos1 in ("補助記号", "記号", "空白"):
                if m.surface == "、":
                    # Comma terminates current bunsetsu without breaking clause context
                    flush_bunsetsu()
                else:
                    flush_clause()
                continue

            if not current_buf:
                current_buf.append(m)
                continue

            if self._starts_new_bunsetsu(current_buf, m):
                flush_bunsetsu()
            current_buf.append(m)

        flush_clause()
        return clauses

    @staticmethod
    def _starts_new_bunsetsu(buf: list[Morpheme], nxt: Morpheme) -> bool:
        prev = buf[-1]

        # Prefixes attach forward; if buffer only has prefixes, keep attaching
        if all(x.pos1 == "接頭辞" for x in buf):
            return False

        # Functional attachments (particles, auxiliaries, suffixes) attach to current bunsetsu
        if nxt.pos1 in ("助詞", "助動詞", "接尾辞"):
            return False

        # Nominal compound continuation: noun/pronoun/adjectival-noun + noun/counter
        if prev.pos1 in _NOMINAL_HEAD_POS1 and nxt.pos1 in _NOMINAL_HEAD_POS1:
            return False

        # Honorific prefix 'お'/'ご' inside polite predicate:
        # e.g., 'お願い + いたします' (お + 願い + いたし + ます) stays one bunsetsu,
        # whereas after a particle ('お手数を | おかけします') starts a new bunsetsu!
        if nxt.pos1 == "接頭辞":
            return True

        # Non-independent / auxiliary verbs ('非自立可能'):
        # 1) After 'て'/'で'/'ば' (e.g., '向かって + います', '教えて + ください', 'なければ + ならない') -> attach!
        if nxt.pos1 == "動詞" and nxt.pos2 == "非自立可能":
            if prev.pos1 == "助詞" and prev.surface in ("て", "で", "ば", "ちゃ", "じゃ"):
                return False
            # 2) After verbal/nominal head without intervening case particle:
            # e.g., '整理 + して', 'ご連絡 + いたします', 'ご対応 + いただけます', 'ご安心 + ください', '問題 + ありません', 'お願い + します'
            if prev.pos1 in _NOMINAL_HEAD_POS1 or (
                prev.pos1 == "動詞" and prev.c_form.startswith("連用形")
            ):
                return False

        # Adjective 'ない'/'よい' directly following 'ては'/'では'/ren'yokei or noun ('問題 + ないです')
        if nxt.pos1 == "形容詞" and nxt.pos2 == "非自立可能":
            if prev.pos1 in ("助詞", "動詞", "形容詞", "助動詞") or prev.surface in ("問題", "間違い", "仕方", "違い"):
                return False

        # Otherwise any content POS starts a new bunsetsu
        if nxt.pos1 in _CONTENT_START_POS1:
            return True

        return True

    @staticmethod
    def _build_bunsetsu(morphemes: list[Morpheme]) -> Bunsetsu:
        tup = tuple(morphemes)
        surface = "".join(m.surface for m in tup)
        reading = "".join(m.reading for m in tup)

        # Detect nominal stem (including nominal suffixes like '性', '化', '者', '的') + trailing particle(s)
        # e.g., [可能, 性] + [が], [ご, 確認] + [を], or [それ] + [について]
        stem_end = 0
        while stem_end < len(tup) and (
            tup[stem_end].pos1 == "接頭辞"
            or tup[stem_end].pos1 in _NOMINAL_HEAD_POS1
            or (stem_end > 0 and tup[stem_end].pos1 == "接尾辞")
        ):
            stem_end += 1

        # Also handle 'お/ご + 願い/知らせ/礼/詫び' where UniDic tags the second morpheme as 動詞-非自立可能 連用形
        if (
            stem_end == 1
            and tup[0].pos1 == "接頭辞"
            and len(tup) >= 2
            and tup[1].pos1 == "動詞"
            and tup[1].c_form.startswith("連用形")
        ):
            stem_end = 2

        stem_surface: str | None = None
        stem_reading: str | None = None
        particle_surface: str | None = None
        particle_reading: str | None = None
        is_compound_particle_tail = False
        intra_split: tuple[str, str, str, str] | None = None

        if 0 < stem_end < len(tup):
            head_span = tup[:stem_end]
            rest_span = tup[stem_end:]
            if any(m.pos1 != "接頭辞" for m in head_span):
                h_surf = "".join(m.surface for m in head_span)
                h_read = "".join(m.reading for m in head_span)
                r_surf = "".join(m.surface for m in rest_span)
                r_read = "".join(m.reading for m in rest_span)
                if all(m.pos1 == "助詞" for m in rest_span):
                    stem_surface = h_surf
                    stem_reading = h_read
                    particle_surface = r_surf
                    particle_reading = r_read
                    is_compound_particle_tail = any(m.is_compound_particle for m in rest_span)
                elif rest_span[0].pos1 in ("動詞", "形容詞", "助動詞"):
                    # Intra-bunsetsu nominal/verbal-noun head -> non-independent predicate split!
                    # e.g., ('ご連絡', 'いたします'), ('お願い', 'します'), ('問題', 'ありません'), ('ご安心', 'ください')
                    intra_split = (h_surf, h_read, r_surf, r_read)

        # Detect te-form / ba-form -> auxiliary predicate intra-bunsetsu split
        # e.g., ('教えて', 'ください'), ('降って', 'きました'), ('向かって', 'います'), ('やらなければ', 'ならない')
        if intra_split is None and len(tup) >= 3:
            for idx in range(1, len(tup) - 1):
                m = tup[idx]
                nxt = tup[idx + 1]
                if (
                    m.pos1 == "助詞"
                    and m.surface in ("て", "で", "ば")
                    and nxt.pos1 in ("動詞", "形容詞")
                    and nxt.pos2 == "非自立可能"
                ):
                    head_span = tup[: idx + 1]
                    rest_span = tup[idx + 1 :]
                    intra_split = (
                        "".join(x.surface for x in head_span),
                        "".join(x.reading for x in head_span),
                        "".join(x.surface for x in rest_span),
                        "".join(x.reading for x in rest_span),
                    )
                    break

        return Bunsetsu(
            surface=surface,
            reading=reading,
            morphemes=tup,
            stem_surface=stem_surface,
            stem_reading=stem_reading,
            particle_surface=particle_surface,
            particle_reading=particle_reading,
            is_compound_particle_tail=is_compound_particle_tail,
            intra_split=intra_split,
        )

    def extract_transitions(self, sentence: str) -> list[ExtractedTransition]:
        """Extract all valid Bigram & Trigram phraselet transitions from a clean sentence."""
        content_trs, _ = self.extract_all_transitions(sentence)
        return content_trs

    def extract_particle_and_punct_transitions(self, sentence: str) -> list[ExtractedTransition]:
        """Extract grammatical `nominal_stem -> particle` and `clause/predicate -> punctuation` edges."""
        _, pp_trs = self.extract_all_transitions(sentence)
        return pp_trs

    def extract_all_transitions(
        self,
        sentence: str,
    ) -> tuple[list[ExtractedTransition], list[ExtractedTransition]]:
        """Single-pass extraction of both content phraselet n-grams and grammatical particle/punct edges."""
        morphemes = self.tokenize(sentence)
        if not morphemes:
            return [], []

        clauses: list[list[Bunsetsu]] = []
        current_clause: list[Bunsetsu] = []
        current_buf: list[Morpheme] = []
        pp_out: list[ExtractedTransition] = []

        def emit_stem_particle(b: Bunsetsu) -> None:
            if (
                b.stem_surface
                and b.particle_surface in _ALLOWED_PARTICLE_TARGETS
                and not b.has_unk
                and not b.has_person_name
                and is_valid_context_key(b.stem_surface)
            ):
                if _PURE_HIRAGANA_RE.match(b.stem_surface) and b.stem_surface not in _HIRAGANA_PRONOUN_STEMS:
                    return
                pp_out.append(
                    ExtractedTransition(
                        prev2="",
                        prev1=b.stem_surface,
                        target=b.particle_surface,
                        target_reading=b.particle_reading or b.particle_surface,
                        context_kind="particle_punct",
                    )
                )

        def emit_punct_after_bunsetsu(b: Bunsetsu, punct: str) -> None:
            if b.has_unk or b.has_person_name or not is_valid_context_key(b.surface) or not b.morphemes:
                return
            tail = b.morphemes[-1]
            head = b.morphemes[0]
            if punct == "、":
                is_conj_or_adv = len(b.morphemes) == 1 and head.pos1 in ("接続詞", "副詞")
                is_particle_marked = tail.pos1 == "助詞"
                is_continuative_pred = (
                    tail.pos1 in ("動詞", "形容詞", "助動詞")
                    and (tail.c_form.startswith("連用形") or tail.c_form.startswith("仮定形"))
                )
                if is_conj_or_adv or is_particle_marked or is_continuative_pred:
                    pp_out.append(
                        ExtractedTransition(
                            prev2="",
                            prev1=b.surface,
                            target="、",
                            target_reading="、",
                            context_kind="particle_punct",
                        )
                    )
            else:
                is_complete_pred = (
                    tail.pos1 in ("動詞", "形容詞", "助動詞", "感動詞")
                    and not _is_incomplete_inflection_tail(tail)
                )
                is_final_particle = tail.pos1 == "助詞" and tail.pos2 == "終助詞"
                if is_complete_pred or is_final_particle:
                    pp_out.append(
                        ExtractedTransition(
                            prev2="",
                            prev1=b.surface,
                            target=punct,
                            target_reading=punct,
                            context_kind="particle_punct",
                        )
                    )

        def flush_bunsetsu() -> Bunsetsu | None:
            if not current_buf:
                return None
            b = self._build_bunsetsu(current_buf)
            current_buf.clear()
            current_clause.append(b)
            emit_stem_particle(b)
            return b

        def flush_clause() -> Bunsetsu | None:
            b = flush_bunsetsu()
            if current_clause:
                clauses.append(list(current_clause))
                current_clause.clear()
            return b

        for m in morphemes:
            if m.pos1 in ("補助記号", "記号", "空白"):
                if m.surface == "、":
                    b = flush_bunsetsu()
                    if b is not None:
                        emit_punct_after_bunsetsu(b, "、")
                else:
                    b = flush_clause()
                    if b is not None and m.surface in _SENTENCE_END_PUNCT_MAP:
                        emit_punct_after_bunsetsu(b, _SENTENCE_END_PUNCT_MAP[m.surface])
                continue

            if not current_buf:
                current_buf.append(m)
                continue

            if self._starts_new_bunsetsu(current_buf, m):
                flush_bunsetsu()
            current_buf.append(m)

        flush_clause()

        out: list[ExtractedTransition] = []
        _DROPPABLE_PARTICLES = ("は", "が", "を", "も")
        for clause in clauses:
            for idx, curr in enumerate(clause):
                has_unk = curr.has_unk
                has_person = curr.has_person_name
                tail_m = curr.morphemes[-1] if curr.morphemes else None

                if (
                    curr.stem_surface
                    and curr.particle_surface
                    and curr.is_compound_particle_tail
                    and not has_unk
                    and is_valid_context_key(curr.stem_surface)
                    and is_valid_target_phrase(curr.particle_surface)
                ):
                    out.append(
                        ExtractedTransition(
                            prev2="",
                            prev1=curr.stem_surface,
                            target=curr.particle_surface,
                            target_reading=curr.particle_reading or curr.particle_surface,
                            context_kind="stem",
                        )
                    )

                if curr.intra_split is not None and not has_unk and not has_person:
                    h_surf, _h_read, r_surf, r_read = curr.intra_split
                    if is_valid_context_key(h_surf) and is_valid_target_phrase(r_surf, tail_m):
                        out.append(
                            ExtractedTransition(
                                prev2="",
                                prev1=h_surf,
                                target=r_surf,
                                target_reading=r_read,
                                context_kind="intra",
                            )
                        )
                        if idx >= 1:
                            prev_b = clause[idx - 1]
                            if (
                                not prev_b.has_unk
                                and is_valid_context_key(prev_b.surface)
                                and len(prev_b.surface) + len(h_surf) <= 16
                            ):
                                out.append(
                                    ExtractedTransition(
                                        prev2=prev_b.surface,
                                        prev1=h_surf,
                                        target=r_surf,
                                        target_reading=r_read,
                                        context_kind="intra",
                                    )
                                )

                if idx >= 1 and is_valid_target_phrase(
                    curr.surface,
                    tail_m,
                    has_unk=has_unk,
                    has_person_name=has_person,
                ):
                    prev1 = clause[idx - 1]
                    if not prev1.has_unk and is_valid_context_key(prev1.surface):
                        out.append(
                            ExtractedTransition(
                                prev2="",
                                prev1=prev1.surface,
                                target=curr.surface,
                                target_reading=curr.reading,
                                context_kind="bunsetsu",
                            )
                        )
                        if (
                            prev1.stem_surface
                            and prev1.particle_surface in _DROPPABLE_PARTICLES
                            and prev1.stem_surface != prev1.surface
                            and is_valid_context_key(prev1.stem_surface)
                        ):
                            out.append(
                                ExtractedTransition(
                                    prev2="",
                                    prev1=prev1.stem_surface,
                                    target=curr.surface,
                                    target_reading=curr.reading,
                                    context_kind="stem",
                                )
                            )

                        if idx >= 2:
                            prev2 = clause[idx - 2]
                            if (
                                not prev2.has_unk
                                and is_valid_context_key(prev2.surface)
                                and len(prev2.surface) + len(prev1.surface) <= 16
                            ):
                                out.append(
                                    ExtractedTransition(
                                        prev2=prev2.surface,
                                        prev1=prev1.surface,
                                        target=curr.surface,
                                        target_reading=curr.reading,
                                        context_kind="bunsetsu",
                                    )
                                )
                                if (
                                    prev1.stem_surface
                                    and prev1.particle_surface in _DROPPABLE_PARTICLES
                                    and prev1.stem_surface != prev1.surface
                                    and is_valid_context_key(prev1.stem_surface)
                                    and len(prev2.surface) + len(prev1.stem_surface) <= 16
                                ):
                                    out.append(
                                        ExtractedTransition(
                                            prev2=prev2.surface,
                                            prev1=prev1.stem_surface,
                                            target=curr.surface,
                                            target_reading=curr.reading,
                                            context_kind="stem",
                                        )
                                    )
        return out, pp_out
