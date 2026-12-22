---
language:
- ja
license: cc-by-sa-4.0
task_categories:
- text-generation
- fill-mask
tags:
- ime
- japanese
- ngram
- bigram
- trigram
- next-word-prediction
- zero-query
pretty_name: Japanese Zero-Query Next-Word Bigram & Trigram Dataset
size_categories:
- 100K<n<1M
configs:
- config_name: full
  data_files:
  - split: bigram
    path: data/full/bigram.parquet
  - split: trigram
    path: data/full/trigram.parquet
  - split: particle_punct
    path: data/full/particle_punct.parquet
- config_name: permissive
  data_files:
  - split: bigram
    path: data/permissive/bigram.parquet
  - split: trigram
    path: data/permissive/trigram.parquet
  - split: particle_punct
    path: data/permissive/particle_punct.parquet
---

# Japanese Zero-Query Next-Word N-gram (`japanese-zero-query-ngram`)

Open-source corpus mining pipeline and statistical **Bigram (1-chunk context)** & **Trigram (2-chunk context)** dataset for **Japanese IME zero-query (post-commit next-word) prediction**.

Unlike raw morphological n-grams (which over-predict single-character particles like `は`/`の` or truncated verb stems like `いたし`), this dataset segments modern Japanese sentences into **ergonomic IME phraselets (extended bunsetsu + intra-bunsetsu stem-to-predicate splits)** designed specifically to save keystrokes immediately after a user commits a word or phrase.

## Key Features

- **Zero Disk-Cache Streaming Build**: Streams Parquet row groups via pure HTTP `Range` requests and `.jsonl` / `.jsonl.gz` streams directly in RAM (`0 bytes` written to `~/.cache/huggingface` or temporary disk shards) with periodic singleton pruning (`< 2.5 GB` RAM).
- **Two-Tier UniDic 2.1.2 Phraselet Grammar**:
  - Merges short-unit compound nouns/suffixes (`可能 + 性` -> `可能性`, `ご + 確認` -> `ご確認`) and compound postpositions (`に + つい + て` -> `について`).
  - Extracts both **inter-bunsetsu** transitions (`打ち合わせを -> お願いします`, `いつも + ありがとう -> ございます`) and **intra-bunsetsu** stem-to-predicate / te-form-to-auxiliary transitions (`ご連絡 -> いたします`, `問題 -> ありません`, `雨が + 降って -> きました`).
  - Separately mines **grammatical `nominal_stem -> case/topic particle` and `clause/predicate -> punctuation` distributions** (`context_kind = "particle_punct"`, e.g. `私 -> は,の,も,が`, `ご飯 -> を,が`, `お疲れ様です -> 。,！,、`, `しかし -> 、`) in an isolated budget so runtime IMEs can toggle Gboard-style particle/punctuation suggestions on or off without evicting content words.
- **Domain-Normalized Mixture & Stupid-Backoff Unified Score**:
  - Normalizes per-domain transition distributions across web prose, conversational chat, user questions, and encyclopedia prose so large web crawls never drown out natural spoken/polite Japanese.
  - Prunes redundant trigrams using lift over bigram ($\hat{P}(y \mid x_2, x_1) / \hat{P}(y \mid x_1) \ge 1.8$ or rank promotion) and produces a unified 12-bit quantized score (`1..4095`).
- **Dual License Tracks**:
  - `full` (`CC-BY-SA-4.0`): All sources including RealPersonaChat & Japanese Wikipedia.
  - `permissive` (`CC-BY-4.0` + `ODC-By-1.0` attribution, no ShareAlike): FineWeb-2, LLM-jp Arena user-only prompts, modern-kana Aozora Bunko, and CC0 curated phrases.
- **5-Layer Safety & Non-Contamination Guardrails**:
  - Multi-document frequency (`doc_freq`) $k$-anonymity threshold, verified UniDic vocabulary constraint, person-name proper noun target suppression, pinned upstream commit SHAs, and evaluation benchmark leak filtering (AJIMEE / Anthy).

## Quick Usage

### Loading from Hugging Face Datasets

```python
from datasets import load_dataset

bigram_ds = load_dataset("KazumaNaka/japanese-zero-query-ngram", "full", split="bigram")
trigram_ds = load_dataset("KazumaNaka/japanese-zero-query-ngram", "full", split="trigram")
```

### Building Locally (Zero Disk Cache)

```bash
PYTHONPATH=src python3 -m jzqn.cli build \
  --output-dir artifacts/release \
  --max-fineweb-docs 80000 \
  --max-wikipedia-docs 25000
```

### Running Tests

```bash
PYTHONPATH=src pytest
```

## License

- **Pipeline Code**: [MIT License](LICENSE)
- **Curated Seed Rules (`curated/*.tsv`)**: `CC0-1.0`
- **Generated Data**: See [LICENSE-DATA.md](LICENSE-DATA.md) and [NOTICE.md](NOTICE.md).
