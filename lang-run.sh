#!/bin/sh
# Labels, merges gold and trains the synthetic and prose variants for one language: lang-run.sh de|es|fr|it|nl|sv
set -e
cd "$(dirname "$0")"
L=$1
command -v ~/.local/bin/uv || curl -LsSf https://astral.sh/uv/install.sh | sh
UV=~/.local/bin/uv; export PATH=$HOME/.local/bin:$PATH
case $L in de) BASE=de_core_news_lg; TOK=de_core_news_lg; FTL=de;; zh) BASE=data/blank-zh; TOK=$BASE; FTL=; ZHTOK="--nlp.tokenizer.@tokenizers spacy.zh.ChineseTokenizer --nlp.tokenizer.segmenter jieba";; *) BASE=xx_ent_wiki_sm; TOK=data/blank-$L; FTL=xx;; esac
$UV sync -v
[ -z "$FTL" ] || $UV run python -m spacy download $BASE
$UV run python -c "import spacy; spacy.blank('$L', config={'nlp': {'tokenizer': {'segmenter': 'jieba'}}} if '$L' == 'zh' else {}).to_disk('data/blank-$L')"
D=data/$L
V="synth prose"; [ -s data/$L-gretel.jsonl ] || V=prose
touch data/$L-gretel.jsonl data/$L-openpii.jsonl
N="7000 ${PROSE_N:-5000} 4000 600"; FT=4000; NV=20000; DEV=500; EV=500
[ -z "$SMOKE" ] || { N="40 40 40 40"; FT=20; NV=20; DEV=10; EV=10; }
set -- $N
for s in gretel:0:$1 prose:0:$2 openpii:0:$3 hold:0:$4; do
  set -- $(echo $s | tr : ' ')
  $UV run python src/label.py data/$L-$1.jsonl $BASE $D-$1-chunks 0.5 $2 $3
done
PER=$($UV run python -c "import spacy; n=spacy.load('$BASE'); print('PER' if 'ner' in n.pipe_names and 'PER' in n.get_pipe('ner').labels else 'PERSON')")
$UV run python src/gold.py data/$L-openpii.jsonl $D-openpii-chunks $D-openpii-gold.spacy PERSON,LOC $PER
mkdir -p $D-holdgold
$UV run python src/gold.py data/$L-hold.jsonl $D-hold-chunks $D-holdgold/gold.spacy PERSON,LOC,ORG $PER
P=$D-prose-chunks
if [ $L = de ]; then $UV run python src/gold.py data/de-prose.jsonl $P $D-prose-gold.spacy PERSON,LOC,ORG $PER; mkdir -p $D-prose-g; ln -sf ../$L-prose-gold.spacy $D-prose-g/; P=$D-prose-g; fi
for v in $V; do
  mkdir -p $D-$v-all $D-$v
  for f in $D-gretel-chunks/*.spacy; do [ -e "$f" ] || continue; ln -sf ../$L-gretel-chunks/$(basename $f) $D-$v-all/a-$(basename $f); done
  ln -sf ../$L-openpii-gold.spacy $D-$v-all/c-openpii-gold.spacy
done
for f in $P/*.spacy; do ln -sf ../$(basename $P)/$(basename $f) $D-prose-all/b-$(basename $f); done
for v in $V; do $UV run python src/split.py $D-$v-all $D-$v/train.spacy $D-dev.spacy $DEV; done
for v in ${FTL:+$V}; do
  $UV run python -m spacy train configs/finetune.cfg --nlp.lang $FTL --paths.base $BASE --paths.train $D-$v --paths.dev $D-dev.spacy --training.max_steps $FT --training.eval_frequency $EV --output training/$L-$v -VV > train-$L-$v.log 2>&1 &
done; wait
for v in $V; do
  $UV run python -m spacy train configs/novec.cfg --nlp.lang $L $ZHTOK --paths.base $TOK --paths.train $D-$v --paths.dev $D-dev.spacy --training.max_steps $NV --training.eval_frequency $EV --output training/$L-$v-novec -VV > train-$L-$v-novec.log 2>&1 &
done; wait
M=${FTL:+$BASE}
for m in ${FTL:+$V} $(for v in $V; do echo $v-novec; done); do
  [ -d training/$L-$m/model-best ] || { echo "training $L-$m failed"; exit 1; }; M="$M training/$L-$m/model-best"
done
$UV run python src/agree.py $M $D-hold-chunks > agree-$L-gliner.log 2>&1
if grep -q '"gold": \[\[' data/$L-hold.jsonl; then $UV run python src/agree.py $M $D-holdgold > agree-$L-gold.log 2>&1; fi
echo pipeline done
