# Data License & Upstream Provenance (`LICENSE-DATA.md`)

All pipeline source code in this repository is licensed under the [MIT License](LICENSE).
The curated seed files under `curated/*.tsv` authored in this repository are dedicated to the public domain under [CC0 1.0 Universal](https://creativecommons.org/publicdomain/zero/1.0/) (`CC0-1.0`).

The generated statistical zero-query next-word n-gram tables (Bigram and Trigram statistics; no raw source documents or sentences are redistributed) are published in **two license tracks** so downstream open-source and commercial projects can choose the track compatible with their distribution requirements.
Upstream datasets are **not** relicensed; each contributing upstream dataset retains its original license and attribution notices documented below and in [NOTICE.md](NOTICE.md).

---

## 1. Two Published Dataset Tracks

### Track A: `full` (`CC-BY-SA-4.0`)
- **Compilation / Adaptation License**: [Creative Commons Attribution-ShareAlike 4.0 International (`CC BY-SA 4.0`)](https://creativecommons.org/licenses/by-sa/4.0/)
- **Included Sources**: `curated`, `fineweb2`, `chat_persona`, `wikimedia`, `arena_user`, `aozora_modern`
- **Compatibility**: Recommended for open-source IMEs (including F-Droid and Google Play distributions) that already provide `CC BY-SA 4.0` attribution and share-alike notices for dictionary data.
- **Note on Wikipedia 3.0/4.0 Compatibility**: Where upstream Wikimedia snapshots carry `CC BY-SA 3.0` metadata alongside `CC BY-SA 4.0`, adaptations are distributed under `CC BY-SA 4.0` pursuant to Section 4(b) compatibility terms of `CC BY-SA 3.0`.

### Track B: `permissive` (No ShareAlike; `CC-BY-4.0` + `ODC-By-1.0` Attribution)
- **Compilation License**: [Creative Commons Attribution 4.0 International (`CC BY 4.0`)](https://creativecommons.org/licenses/by/4.0/), preserving upstream `ODC-By 1.0` and `BSD 3-Clause` attribution requirements.
- **Included Sources**: `curated`, `fineweb2`, `arena_user`, `aozora_modern` (strictly excludes any `CC BY-SA` sources).
- **Compatibility**: Suitable for projects requiring attribution-only data without ShareAlike obligations.

---

## 2. Pinned Upstream Sources

| Source Key | Dataset / Repository | Pinned Revision (SHA) | Upstream License | Track Inclusion | Filtering & Scope |
| --- | --- | --- | --- | --- | --- |
| `curated` | `curated/*.tsv` (this repository) | Repository HEAD | `CC0-1.0` | `full`, `permissive` | Hand-curated Japanese greetings, business honorifics, adverbial collocations, and everyday phrases |
| `fineweb2` | [`HuggingFaceFW/fineweb-2`](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2) (`jpn_Jpan`) | `af9c13333eb981300149d5ca60a8e9d659b276b9` | `ODC-By 1.0` + Common Crawl Terms of Use | `full`, `permissive` | Complete Japanese prose sentences only; navigation menus and boilerplate excluded |
| `chat_persona` | [`JINIAC/real-persona-chat`](https://huggingface.co/datasets/JINIAC/real-persona-chat) (upstream: [`nu-dialogue/real-persona-chat`](https://github.com/nu-dialogue/real-persona-chat)) | `c285b5064f90166c2843ec56a63b58d42bd2f538` | `CC BY-SA 4.0` | `full` only | Spoken/chat dialogue turns only; leading SFT system persona prompt blocks stripped |
| `wikimedia` | [`wikimedia/wikipedia`](https://huggingface.co/datasets/wikimedia/wikipedia) (`20231101.ja`) | `b04c8d1ceb2f5cd4588862100d08de323dccfbaa` | `CC BY-SA 3.0` / `CC BY-SA 4.0` | `full` only | Natural prose paragraphs only; parenthetical birth/reading headers, tables, and lists stripped |
| `arena_user` | [`llm-jp/llm-jp-chatbot-arena-conversations`](https://huggingface.co/datasets/llm-jp/llm-jp-chatbot-arena-conversations) | `92864ad27782ab4675593e702b6a845880bd5ae1` | `CC BY 4.0` (**user prompts only**) | `full`, `permissive` | Strictly `role == "user"` turns with `language == "ja"` and `openai_moderation.flagged == false`; assistant model outputs are never read or counted |
| `aozora_modern` | [`globis-university/aozorabunko-clean`](https://huggingface.co/datasets/globis-university/aozorabunko-clean) | `42a9c9c0f1d67e6a5554d9bea4201973dc9b049c` | `CC BY 4.0` (public-domain source works) | `full`, `permissive` | Strictly modern orthography (`文字遣い種別 == "新字新仮名"`) with `作品著作権フラグ == "なし"` and `人物著作権フラグ == "なし"` |

---

## 3. Morphological Analyzer & Lexicon Notice (UniDic 2.1.2)

Chunk segmentation, reading estimation, and out-of-vocabulary filtering use `fugashi` (MIT License) with `unidic-lite` (`UniDic 2.1.2`, Copyright The UniDic Consortium).
`unidic-mecab` is triple-licensed under the GPL, LGPL, or **BSD 3-Clause License**. This project elects the **BSD 3-Clause License** option; see [NOTICE.md](NOTICE.md) for the preserved copyright notice and disclaimer.

---

## 4. Privacy, Safety, and Benchmark Non-Contamination Guarantees

1. **No Raw Text Redistribution & Document-Frequency Gate ($k$-Anonymity)**: Only short-unit phraselet Bigram/Trigram transition statistics observed across multiple independent documents (`doc_freq` threshold) are exported, preventing memorization of personal data or single-author passages.
2. **Verified Lexicon & Person-Name Suppression**: Chunks containing out-of-vocabulary tokens, URLs, emails, phone numbers, or person-name proper nouns (`名詞,固有名詞,人名`) in target position are excluded.
3. **Evaluation Benchmark Non-Contamination**: Evaluation prompts and reference sentences from public Japanese IME benchmarks (such as AJIMEE-Bench and Anthy evaluation sets) are never used as training/mining inputs and are actively checked via normalized substring leak filtering when local benchmark files are supplied during verification.
