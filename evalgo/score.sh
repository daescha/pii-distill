#!/bin/sh
# Scores the hashner exports under MODELDIR/<lang> per language: [EVAL=file] score.sh MODELDIR [gretel|openpii]
set -e
H=$(cd "$(dirname "$0")/../../hashner" && pwd); P=$(cd "$(dirname "$0")/../../presidio-go" && pwd)
M=$(cd "$1" && pwd); cd "$(dirname "$0")"
EVAL=${EVAL:-$P/testdata/eval_${2:-gretel}.jsonl.gz} MODELS=$M CGO_ENABLED=1 CGO_CFLAGS=-I$H/include \
  CGO_LDFLAGS="-L$H/target/release -Wl,-rpath,$H/target/release" GOWORK=off go test -count=1 -tags hashner -run TestPerLanguage -v .
