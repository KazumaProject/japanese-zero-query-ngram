"""Unit tests for text normalization, prompt/boilerplate stripping, and benchmark leak filtering."""

from __future__ import annotations

import json
from pathlib import Path

from jzqn.normalize import (
    BenchmarkLeakFilter,
    clean_wikipedia_article,
    is_clean_sentence,
    is_modern_aozora_record,
    normalize_text,
    split_and_filter_sentences,
    strip_real_persona_chat_prompt,
)


def test_strip_real_persona_chat_prompt_removes_sft_header() -> None:
    turn0 = (
        "あなたはチャットボットです。\n"
        "以下の人物設定に基づいてロールプレイを行い、ユーザーと楽しく会話します。\n"
        "・大阪生まれ大阪育ちです。\n"
        "・毎日お酒を飲みます。\n\n"
        "こんにちは！今日の夕食は何にしますか？"
    )
    assert strip_real_persona_chat_prompt(0, turn0) == "こんにちは！今日の夕食は何にしますか？"
    # Subsequent turns are preserved untouched
    assert strip_real_persona_chat_prompt(1, "私も今考えていたところです。") == "私も今考えていたところです。"
    # Malformed prompt without actual utterance is dropped
    assert strip_real_persona_chat_prompt(0, "あなたはチャットボットです。\n・設定のみ") == ""


def test_clean_wikipedia_article_strips_lead_parens_lists_and_footnotes() -> None:
    raw = (
        "アンパサンド（&, 英語: ampersand）は、並立助詞を意味する記号である。\n"
        "* 箇条書きの項目は除外されるべき。\n"
        "{| class=\"wikitable\"\n"
        "現代の日本語入力システムでも広く利用されている。\n"
        "== 脚注 ==\n"
        "ここは脚注以降の文章なので絶対に読まれないべきである。\n"
    )
    cleaned = clean_wikipedia_article(raw)
    sents = split_and_filter_sentences(cleaned, require_terminal_punct=True)
    assert sents == [
        "アンパサンドは、並立助詞を意味する記号である。",
        "現代の日本語入力システムでも広く利用されている。",
    ]


def test_sentence_filters_block_web_boilerplate_pii_ai_meta_and_archaic() -> None:
    # Web navigation menus without terminal punctuation
    assert is_clean_sentence(normalize_text("本文へジャンプ"), require_terminal_punct=True) is False
    assert is_clean_sentence(normalize_text("外部リンク一覧"), require_terminal_punct=True) is False
    assert is_clean_sentence(normalize_text("資料をご確認のうえお申し込みください。"), require_terminal_punct=True) is True

    # PII / URLs / Emails / Phone numbers
    assert is_clean_sentence("詳細は https://example.jp/info を参照してください。") is False
    assert is_clean_sentence("連絡先は support@example.co.jp までお願いします。") is False
    assert is_clean_sentence("お電話は 03-1234-5678 までご連絡ください。") is False

    # AI roleplay / meta instructions vs genuine Japanese user questions
    assert is_clean_sentence("あなたはITエンジニアです。設計をレビューしてください。", check_ai_meta=True) is False
    assert is_clean_sentence("以下の文章を要約してください。", check_ai_meta=True) is False
    assert (
        is_clean_sentence(
            "東京で一人暮らしを始めました。休日のおすすめの過ごし方はありますか?",
            check_ai_meta=True,
        )
        is True
    )

    # Modern vs archaic Aozora records
    assert is_modern_aozora_record(
        {"meta": {"文字遣い種別": "新字新仮名", "作品著作権フラグ": "なし", "人物著作権フラグ": "なし"}}
    ) is True
    assert is_modern_aozora_record(
        {"meta": {"文字遣い種別": "旧字旧仮名", "作品著作権フラグ": "なし", "人物著作権フラグ": "なし"}}
    ) is False
    assert is_clean_sentence("それは実に不思議なことだと思ふのである。", check_archaic=True) is False


def test_benchmark_leak_filter_blocks_exact_and_15char_substring_matches(tmp_path: Path) -> None:
    bench_file = tmp_path / "ajimee_mock.jsonl"
    bench_file.write_text(
        json.dumps(
            {
                "id": "ajimee-test-1",
                "left": "きっかけで、漫画の仕事",
                "right": "なった。",
                "reading": "のいらいがくるように",
                "acceptable_answers": ["の依頼が来るように"],
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    lf = BenchmarkLeakFilter.from_benchmark_jsonls([bench_file], min_window_chars=15)
    assert lf.is_leaked("それがきっかけで、漫画の仕事の依頼が来るようになった。") is True
    assert lf.is_leaked("明日の打ち合わせの資料を事前に共有いたします。") is False
