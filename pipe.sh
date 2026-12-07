#!/bin/sh
# Builds the distilled and gold sets and trains both
set -e
cd "$(dirname "$0")"
UV=uv
mkdir -p data/dist-all data/gold-all data/dist data/gold
for f in data/mix-chunks/*.spacy; do ln -sf ../mix-chunks/$(basename $f) data/dist-all/a-$(basename $f); ln -sf ../mix-chunks/$(basename $f) data/gold-all/a-$(basename $f); done
for f in data/openpii-chunks/*.spacy; do ln -sf ../openpii-chunks/$(basename $f) data/dist-all/b-$(basename $f); done
$UV run python src/gold.py data/en-openpii4k.jsonl data/openpii-chunks data/openpii-gold.spacy
ln -sf ../openpii-gold.spacy data/gold-all/b-openpii-gold.spacy
$UV run python src/split.py data/dist-all data/dist/train.spacy data/mix-dev.spacy 500
$UV run python src/split.py data/gold-all data/gold/train.spacy data/mix-dev-gold.spacy 500
for v in dist gold; do
  $UV run python -m spacy train configs/finetune.cfg --paths.train data/$v --paths.dev data/mix-dev.spacy --training.max_steps 4000 --output training/en-$v -VV > train-$v.log 2>&1
done
echo pipeline done
