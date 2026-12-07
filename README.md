# pii-distill

Fine-tunes spaCy CNN NER models for high PERSON, LOC and ORG recall in [hashner](../hashner).
Labels come from GLiNER (`urchade/gliner_multi-v2.1`, threshold 0.5, 200-word windows) and OpenPII gold.

## Data

| file | content |
|---|---|
| `data/en-mix.jsonl` | 7k Gretel PII train texts plus 5k Enron mails (`src/corpus_pii.py`) |
| `data/en-enron-hold.jsonl` | 600 Enron mails from held-out mailboxes, used only for scoring |
| `data/en-openpii4k.jsonl` | 4k OpenPII English texts from the train split, with gold spans (`src/openpii.py`) |

The OpenPII validation split is never used for training.

## Reproduce (en)

```sh
uv sync
uv run python src/label.py data/en-mix.jsonl en_core_web_lg data/mix-chunks 0.5 0 12000
uv run python src/label.py data/en-openpii4k.jsonl en_core_web_lg data/openpii-chunks 0.5 0 4000
uv run python src/label.py data/en-enron-hold.jsonl en_core_web_lg data/hold-chunks 0.5 0 600
uv run python src/gold.py data/en-openpii4k.jsonl data/openpii-chunks data/openpii-gold.spacy
```

`label.py` writes one DocBin per 320 texts and resumes from the chunks it finds.
`pipe.sh` links the chunks into `data/dist-all` (mix plus OpenPII GLiNER labels) and `data/gold-all` (mix plus OpenPII gold).
It splits each with `src/split.py` (the first 500 mix texts are dev) and trains both:

```sh
uv run python -m spacy train configs/finetune.cfg --paths.train data/dist --paths.dev data/mix-dev.spacy \
  --training.max_steps 4000 --output training/en-dist
```

Export and score with hashner:

```sh
(cd ../hashner && uv run python export.py ../pii-distill/training/en-dist/model-best ../pii-distill/models/export/en-dist)
cd evalgo && CGO_ENABLED=1 ... MODELS=../models/dist go test -tags hashner -run TestPerLanguage -v .
uv run python src/agree.py training/en-dist/model-best data/hold-chunks
```

`EVAL` selects the eval set; the default is the presidio-go Gretel eval.

## Results (en, hashner export)

Recall/precision. Enron holdout scores agreement with GLiNER labels.

| Model | Gretel PER | Gretel LOC | Gretel ORG | OpenPII PER | OpenPII LOC | Enron PER | Enron ORG |
|---|---|---|---|---|---|---|---|
| en_core_web_lg | .769/.498 | .521/.435 | .747/.243 | .760/.788 | .473/.876 | .569/.684 | .323/.385 |
| wiki | .653/.495 | .796/.497 | .738/.263 | .625/.711 | .667/.703 | .588/.663 | .327/.434 |
| en-dist | .819/.425 | .904/.638 | .776/.417 | .928/.879 | .783/.932 | .707/.791 | .440/.613 |
| en-gold | .802/.410 | .912/.645 | .767/.411 | .934/.928 | .776/.959 | .709/.787 | .445/.618 |
| en-gold-novec (6 MB, `configs/novec.cfg`) | .837/.383 | .912/.613 | .762/.304 | .905/.873 | .716/.941 | .663/.752 | .483/.574 |

The OpenPII eval comes from the validation split, so it does not overlap the training texts.

## Attribution

OpenPII 1.5M by Ai4Privacy / Ai Suisse SA, CC-BY-4.0, https://huggingface.co/datasets/ai4privacy/pii-masking-openpii-1.5m
