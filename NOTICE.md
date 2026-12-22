# Third-Party Notices (`NOTICE.md`)

This file preserves the upstream attribution and license notices for tools and datasets used to build the `japanese-zero-query-ngram` statistical tables.

---

## 1. UniDic (`unidic-mecab` 2.1.2 via `unidic-lite`) — BSD 3-Clause License Election

`unidic-mecab` is copyrighted free software by **The UniDic Consortium**, and is released under any of the GPL, the LGPL, or the BSD License. This project uses and distributes derived morphological readings/boundaries under the **BSD License** option:

```text
Copyright (c) 2011-2017, The UniDic Consortium
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are
met:

 * Redistributions of source code must retain the above copyright
   notice, this list of conditions and the following disclaimer.
 * Redistributions in binary form must reproduce the above copyright
   notice, this list of conditions and the following disclaimer in the
   documentation and/or other materials provided with the
   distribution.
 * Neither the name of the UniDic Consortium nor the names of its
   contributors may be used to endorse or promote products derived
   from this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
"AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT
OWNER OR CONTRIBUTORS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE,
ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR
OTHER DEALINGS IN THE SOFTWARE.
```

---

## 2. FineWeb-2 (`HuggingFaceFW/fineweb-2`, `jpn_Jpan`)

- **Source**: <https://huggingface.co/datasets/HuggingFaceFW/fineweb-2>
- **Pinned Revision**: `af9c13333eb981300149d5ca60a8e9d659b276b9`
- **License**: Open Data Commons Attribution License v1.0 (`ODC-By 1.0`) (<https://opendatacommons.org/licenses/by/1-0/>) and Common Crawl Terms of Use (<https://commoncrawl.org/terms-of-use>).
- **Processing**: Streamed in-memory; cleaned to complete Japanese sentences and aggregated into document-frequency-filtered short-phrase n-gram transition counts.

---

## 3. RealPersonaChat (`nu-dialogue/real-persona-chat` / `JINIAC/real-persona-chat`)

- **Source**: <https://github.com/nu-dialogue/real-persona-chat> / <https://huggingface.co/datasets/JINIAC/real-persona-chat>
- **Pinned Revision**: `c285b5064f90166c2843ec56a63b58d42bd2f538`
- **Authors**: Yamashita et al. (Nagoya University & Kyoto University Dialogue Group, PACLIC 2023: *RealPersonaChat: A Realistic Persona Chat Corpus with Interlocutors' Own Personalities*).
- **License**: Creative Commons Attribution-ShareAlike 4.0 International (`CC BY-SA 4.0`). Included only in the `full` track.
- **Processing**: Synthetic SFT roleplay headers removed; dialogue utterances segmented into phraselet Bigram/Trigram counts.

---

## 4. LLM-jp Chatbot Arena Conversations (`llm-jp/llm-jp-chatbot-arena-conversations`)

- **Source**: <https://huggingface.co/datasets/llm-jp/llm-jp-chatbot-arena-conversations>
- **Pinned Revision**: `92864ad27782ab4675593e702b6a845880bd5ae1`
- **Attribution**: LLM-jp (National Institute of Informatics / Research and Development Center for Large Language Models).
- **License**: User prompts are licensed under Creative Commons Attribution 4.0 International (`CC BY 4.0`).
- **Processing**: Strictly `role == "user"` Japanese prompts with `openai_moderation.flagged == false` are read; assistant model completions are completely excluded.

---

## 5. Japanese Wikipedia (`wikimedia/wikipedia`, `20231101.ja`)

- **Source**: <https://huggingface.co/datasets/wikimedia/wikipedia> (<https://ja.wikipedia.org/>)
- **Pinned Revision**: `b04c8d1ceb2f5cd4588862100d08de323dccfbaa`
- **Copyright**: Wikimedia Foundation and Japanese Wikipedia contributors.
- **License**: Creative Commons Attribution-ShareAlike 3.0 Unported / 4.0 International (`CC BY-SA 4.0` adaptation compatibility under Section 4(b)). Included only in the `full` track.
- **Processing**: Markup, parenthetical metadata, lists, and tables removed; aggregated into short-phrase n-gram statistics.

---

## 6. Aozora Bunko Clean (`globis-university/aozorabunko-clean`)

- **Source**: <https://huggingface.co/datasets/globis-university/aozorabunko-clean> (upstream: <https://www.aozora.gr.jp/>)
- **Pinned Revision**: `42a9c9c0f1d67e6a5554d9bea4201973dc9b049c`
- **License**: Creative Commons Attribution 4.0 International (`CC BY 4.0`), compiled exclusively from public-domain works (`作品著作権フラグ == "なし"` and `人物著作権フラグ == "なし"`).
- **Processing**: Restricted to modern Japanese orthography (`文字遣い種別 == "新字新仮名"`); archaic kana sentences excluded; aggregated into n-gram statistics.
