# pii-distill

Fine-tunes spaCy CNN NER models for high PERSON, LOC and ORG recall in [hashner](https://github.com/daescha/hashner).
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
evalgo/score.sh models/dist gretel
uv run python src/agree.py training/en-dist/model-best data/hold-chunks
```

`score.sh` takes `gretel` or `openpii` and needs `../hashner` built and `../presidio-go` checked out.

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

## Reproduce (de, es)

Fetch the prose datasets into `../datasets`:

```sh
hf download GermanEval/germeval_14 --repo-type dataset --revision refs/convert/parquet --local-dir ../datasets/germeval14
hf download wikimedia/wikipedia 20231101.es/train-00000-of-00013.parquet --repo-type dataset --local-dir ../datasets/wiki-es
```

Build the inputs, then label and train one language at a time:

```sh
uv run python src/corpus_pii.py data/raw ../presidio-go/testdata/eval_gretel.jsonl.gz data 12000
uv run python src/openpii.py data 6000 < ../datasets/openpii/train.jsonl
uv run python src/prose.py de ../datasets data 5000 600
uv run python src/prose.py es ../datasets data 5000 600
./lang-run.sh de > run-de.log 2>&1
./lang-run.sh es > run-es.log 2>&1
```

`corpus_pii.py` writes `data/{en,de,es}-gretel.jsonl` and `openpii.py` writes `data/{en,de,es}-openpii.jsonl`.
German prose is GermEval 2014 with gold spans; Spanish prose is Wikipedia with GLiNER labels.
`lang-run.sh` trains `training/<lang>-{synth,prose}` and their `-novec` variants, then writes `agree-<lang>-{gliner,gold}.log`.
`SMOKE=1 ./lang-run.sh de` runs every step on 40 texts.
Spanish fine-tunes `xx_ent_wiki_sm` because the `es_core_news` models are GPL-3.0.

French, Italian, Dutch and Swedish follow the Spanish recipe; their Gretel train files go in `data/raw-eu`:

```sh
for n in Dutch France Italian Swedish; do hf download gretelai/synthetic_pii_finance_multilingual data/${n}_train-00000-of-00001.parquet --repo-type dataset --local-dir ../datasets/gretel-train; mkdir -p data/raw-eu; cp ../datasets/gretel-train/data/${n}_train-*.parquet data/raw-eu/gretel-${n}_train.parquet; done
for l in fr it nl sv; do hf download wikimedia/wikipedia --repo-type dataset --include "20231101.$l/train-00000-*" --local-dir ../datasets/wiki-$l; done
hf download eriktks/conll2002 --repo-type dataset --revision refs/convert/parquet --include 'nl/*' --local-dir ../datasets/conll2002
uv run python src/corpus_pii.py data/raw-eu ../presidio-go/testdata/eval_gretel.jsonl.gz data 12000
uv run python src/corpus_pii.py data/raw ../presidio-go/testdata/eval_gretel.jsonl.gz data 12000
uv run python src/openpii.py data 6000 fr it nl sv < ../datasets/openpii/train.jsonl
for l in fr it nl sv; do uv run python src/prose.py $l ../datasets data 5000 600; ./lang-run.sh $l > run-$l.log 2>&1; done
```

The second `corpus_pii.py` run restores the Enron files that the first one empties.
OpenPII has no Swedish texts, and only Dutch has a CoNLL-2002 gold holdout; the others hold out Wikipedia paragraphs.

Export and score each language under `models/<set>/<lang>`:

```sh
(cd ../hashner && uv run python export.py ../pii-distill/training/de-prose/model-best ../pii-distill/models/export/de-prose)
mkdir -p models/de-es && ln -sfn ../export/de-prose models/de-es/de && ln -sfn ../export/es-prose models/de-es/es
evalgo/score.sh models/de-es gretel
evalgo/score.sh models/de-es openpii
```

## Results (de, es, hashner export)

Recall/precision.

| Model | Gretel PER | Gretel LOC | Gretel ORG | OpenPII PER | OpenPII LOC |
|---|---|---|---|---|---|
| de_core_news_lg | .709/.427 | .601/.312 | .535/.209 | .836/.837 | .672/.791 |
| de-prose ([hashner-de-pii](https://huggingface.co/daescha/hashner-de-pii)) | .816/.498 | .872/.567 | .770/.365 | .916/.985 | .906/.923 |
| de-prose-novec ([hashner-de-pii-small](https://huggingface.co/daescha/hashner-de-pii-small)) | .826/.457 | .888/.486 | .828/.294 | .869/.923 | .899/.898 |
| xx_ent_wiki_sm | .667/.265 | .551/.169 | .339/.165 | .657/.562 | .657/.659 |
| es-prose ([hashner-es-pii](https://huggingface.co/daescha/hashner-es-pii)) | .751/.537 | .827/.493 | .668/.419 | .912/.936 | .930/.973 |
| es-prose-novec | .798/.506 | .846/.507 | .664/.444 | .926/.927 | .909/.973 |

## Reproduce (pt, pl, fi, tr, ru, zh)

These languages have no Gretel train data, so `lang-run.sh` trains only the prose variants on Wikipedia with GLiNER labels.
Portuguese, Polish and Finnish also get OpenPII gold; OpenPII has no Turkish or Russian texts.

```sh
for l in pt pl fi tr ru zh; do hf download wikimedia/wikipedia --repo-type dataset --include "20231101.$l/train-00000-*" --local-dir ../datasets/wiki-$l; done
uv run python src/openpii.py data 4000 pt pl fi zh < ../datasets/openpii/train.jsonl
for l in pt pl fi tr ru zh; do uv run python src/prose.py $l ../datasets data 5000 600; ./lang-run.sh $l > run-$l.log 2>&1; done
```

Chinese trains only `zh-prose-novec` on a blank pipeline with the jieba segmenter, because no CNN Chinese base model uses jieba.
Its export ships the jieba dictionary as `jieba.txt`.
Chinese Wikipedia paragraphs are kept from 100 characters, the other languages from 200.

Score with `score.sh` as above; `EVAL` overrides the eval file and needs an absolute path:

```sh
evalgo/score.sh models/new-prose openpii
EVAL=$PWD/data/eval_openpii_zh.jsonl.gz evalgo/score.sh models/zh
```

`data/eval_openpii_zh.jsonl.gz` is the presidio-go OpenPII eval plus 300 Chinese texts from the OpenPII validation split.

## Results (fr, it, nl, sv, pt, pl, fi, zh, hashner export)

Recall/precision. "—" marks an entity the eval set does not cover for that language.
Gretel covers fr, it, nl and sv; OpenPII has no ORG spans.

| Model | Gretel PER | Gretel LOC | Gretel ORG | OpenPII PER | OpenPII LOC |
|---|---|---|---|---|---|
| fr: xx_ent_wiki_sm | .723/.263 | .608/.273 | .439/.164 | .722/.607 | .428/.534 |
| fr: fr_core_news_lg | .741/.349 | .665/.219 | .619/.207 | .732/.760 | .475/.477 |
| fr-prose ([hashner-fr-pii](https://huggingface.co/daescha/hashner-fr-pii)) | .746/.566 | .894/.673 | .636/.492 | .839/.919 | .654/.921 |
| fr-prose-novec | .785/.483 | .922/.604 | .731/.406 | .900/.857 | .672/.877 |
| it: xx_ent_wiki_sm | .701/.242 | .667/.206 | .307/.152 | .581/.595 | .454/.534 |
| it-synth ([hashner-it-pii](https://huggingface.co/daescha/hashner-it-pii)) | .808/.464 | .922/.714 | .711/.433 | .849/.815 | .740/.949 |
| it-synth-novec | .808/.435 | .909/.699 | .774/.385 | .826/.747 | .702/.848 |
| it-prose | .767/.531 | .909/.731 | .672/.438 | .815/.837 | .683/.943 |
| it-prose-novec | .881/.416 | .901/.696 | .742/.393 | .913/.727 | .700/.898 |
| nl: xx_ent_wiki_sm | .644/.315 | .528/.133 | .481/.229 | .707/.711 | .385/.495 |
| nl-synth ([hashner-nl-pii](https://huggingface.co/daescha/hashner-nl-pii)) | .748/.555 | .851/.548 | .688/.505 | .876/.862 | .834/.943 |
| nl-synth-novec | .705/.503 | .821/.509 | .670/.449 | .837/.829 | .794/.898 |
| nl-prose | .741/.517 | .826/.529 | .640/.507 | .870/.859 | .825/.931 |
| nl-prose-novec | .743/.419 | .815/.518 | .668/.413 | .853/.796 | .768/.883 |
| sv: xx_ent_wiki_sm | .639/.211 | .565/.161 | .512/.221 | .692/.425 | .252/.452 |
| sv-synth | .664/.512 | .860/.702 | .763/.393 | .559/.860 | .554/.963 |
| sv-synth-novec | .674/.435 | .884/.623 | .732/.459 | .490/.686 | .641/.905 |
| sv-prose ([hashner-sv-pii](https://huggingface.co/daescha/hashner-sv-pii)) | .713/.524 | .879/.658 | .715/.456 | .681/.844 | .616/.953 |
| sv-prose-novec | .703/.459 | .923/.600 | .711/.401 | .608/.756 | .663/.873 |
| pt: xx_ent_wiki_sm | — | — | — | .744/.632 | .462/.564 |
| pt-prose ([hashner-pt-pii](https://huggingface.co/daescha/hashner-pt-pii)) | — | — | — | .898/.974 | .969/.953 |
| pt-prose-novec | — | — | — | .925/.935 | .974/.962 |
| pl: xx_ent_wiki_sm | — | — | — | .653/.605 | .427/.490 |
| pl-prose ([hashner-pl-pii](https://huggingface.co/daescha/hashner-pl-pii)) | — | — | — | .924/.961 | .955/.972 |
| pl-prose-novec | — | — | — | .911/.960 | .946/.942 |
| fi: xx_ent_wiki_sm | — | — | — | .668/.377 | .230/.398 |
| fi-prose ([hashner-fi-pii](https://huggingface.co/daescha/hashner-fi-pii)) | — | — | — | .932/.941 | .955/.937 |
| fi-prose-novec | — | — | — | .887/.896 | .946/.868 |
| zh: xx_ent_wiki_sm | — | — | — | .090/.400 | .024/.106 |
| zh-prose-novec ([hashner-zh-pii](https://huggingface.co/daescha/hashner-zh-pii)) | — | — | — | .857/.962 | .949/.935 |

Neither eval set has Turkish or Russian texts.
For those, `agree-<lang>-gliner.log` scores agreement with GLiNER labels on 600 held-out Wikipedia paragraphs (spaCy, before export):

| Model | PER | LOC | ORG |
|---|---|---|---|
| tr: xx_ent_wiki_sm | .597/.230 | .336/.317 | .183/.489 |
| tr-prose ([hashner-tr-pii](https://huggingface.co/daescha/hashner-tr-pii)) | .617/.744 | .688/.668 | .542/.624 |
| tr-prose-novec | .602/.619 | .612/.643 | .503/.552 |
| ru: xx_ent_wiki_sm | .683/.599 | .756/.576 | .211/.596 |
| ru-prose ([hashner-ru-pii](https://huggingface.co/daescha/hashner-ru-pii)) | .696/.693 | .727/.736 | .419/.621 |
| ru-prose-novec | .617/.709 | .676/.705 | .374/.454 |

## Attribution

OpenPII 1.5M by Ai4Privacy / Ai Suisse SA, CC-BY-4.0, https://huggingface.co/datasets/ai4privacy/pii-masking-openpii-1.5m
GermEval 2014 NER by Benikova et al., CC-BY-4.0, https://sites.google.com/site/germeval2014ner/
Spanish, French, Italian, Dutch, Swedish, Portuguese, Polish, Finnish, Turkish, Russian and Chinese Wikipedia, CC-BY-SA-4.0, https://huggingface.co/datasets/wikimedia/wikipedia
