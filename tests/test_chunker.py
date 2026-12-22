"""Unit tests for the two-tier UniDic 2.1.2 phraselet chunker."""

from __future__ import annotations

from jzqn.chunker import PhraseletChunker


def test_compound_nouns_and_suffixes_do_not_fracture() -> None:
    chunker = PhraseletChunker()
    trs = chunker.extract_transitions("可能性があると思います。")
    by_pair = {(t.context_key, t.target) for t in trs}

    # '可能 + 性' must stay merged as '可能性', never fractured into '性が'
    assert not any(t.context_key in ("性", "性が") for t in trs)
    assert ("可能性が", "あると思います") in by_pair or ("可能性が", "あると") in by_pair
    assert any(t.context_key == "可能性" for t in trs)


def test_compound_postpositions_and_te_auxiliaries_are_extracted() -> None:
    chunker = PhraseletChunker()
    trs = chunker.extract_transitions("それについて詳しく教えてください。")
    by_pair = {(t.context_key, t.target) for t in trs}

    assert ("それ", "について") in by_pair
    assert ("それについて", "詳しく") in by_pair
    assert ("詳しく", "教えてください") in by_pair
    assert ("教えて", "ください") in by_pair
    # No truncated stems like 'つい' or '教え' as targets
    assert not any(t.target in ("つい", "教え", "に") for t in trs)


def test_intra_bunsetsu_polite_predicates_and_comma_bridging() -> None:
    chunker = PhraseletChunker()
    trs = chunker.extract_transitions("お手数をおかけしますが、ご連絡いたします。")
    by_pair = {(t.context_key, t.target) for t in trs}

    assert ("ご連絡", "いたします") in by_pair
    # Comma bridges context without leaking '、' into keys or targets
    assert ("おかけしますが", "ご連絡いたします") in by_pair
    assert not any("、" in t.context_key or "、" in t.target for t in trs)
    # Truncated 'いたし' must never appear as a target
    assert not any(t.target == "いたし" for t in trs)


def test_trigram_extraction_for_rain_and_polite_requests() -> None:
    chunker = PhraseletChunker()
    trs = chunker.extract_transitions("朝から雨が降ってきました。")
    trigrams = {(t.prev2, t.prev1, t.target) for t in trs if t.order == 3}

    assert ("雨が", "降って", "きました") in trigrams


def test_suppresses_single_hiragana_year_keys_and_person_name_targets() -> None:
    chunker = PhraseletChunker()
    trs = chunker.extract_transitions("2024年に山田太郎が東京を訪れました。")

    # Year/date key '2024年に' must not bloat statistical keys
    assert not any("2024" in t.context_key or "2024" in t.target for t in trs)
    # Person proper noun '山田太郎' must never be predicted as a zero-query target
    assert not any("山田" in t.target or "太郎" in t.target for t in trs)
    # Single-hiragana particles must never appear as standalone targets or keys
    assert not any(len(t.target) == 1 for t in trs)


def test_obligatory_ni_particle_is_not_dropped_in_stem_extraction() -> None:
    chunker = PhraseletChunker()
    trs = chunker.extract_transitions("大変お世話になりました。")
    by_pair = {(t.context_key, t.target) for t in trs}

    assert ("お世話に", "なりました") in by_pair
    # Dropping obligatory 'に' would produce ungrammatical 'お世話 -> なりました'
    assert ("お世話", "なりました") not in by_pair


def test_particle_and_punctuation_extraction_is_grammatically_guarded() -> None:
    chunker = PhraseletChunker()
    pp = chunker.extract_particle_and_punct_transitions("しかし、私は東京でご飯を食べました。")
    pairs = {(t.context_key, t.target) for t in pp}

    assert ("しかし", "、") in pairs
    assert ("私", "は") in pairs
    assert ("東京", "で") in pairs
    assert ("ご飯", "を") in pairs
    assert ("食べました", "。") in pairs

    # Bare noun headline ending in '。' must NOT emit noun -> '。'
    noun_end = chunker.extract_particle_and_punct_transitions("私の趣味は読書。")
    noun_pairs = {(t.context_key, t.target) for t in noun_end}
    assert ("読書", "。") not in noun_pairs
    # Unconverted non-pronoun pure-hiragana stem ('たから') must NOT emit noun case particles
    hira_end = chunker.extract_particle_and_punct_transitions("たからが見つかった。")
    assert ("たから", "が") not in {(t.context_key, t.target) for t in hira_end}


