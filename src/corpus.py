# Samples Wikipedia sentences from one shard into JSONL: corpus.py LANG PARQUET N OUT EVAL_JSONL_GZ
import gzip
import json
import random
import re
import sys

from datasets import load_dataset

lang, parquet, n, out, eval_path = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4], sys.argv[5]
evals = {json.loads(l)["text"] for l in gzip.open(eval_path, "rt")}
eval_text = "\n".join(evals)
split = re.compile(r"(?<=[.!?])\s+(?=[A-ZÄÖÜÁÉÍÓÚÑ¿¡])")
rng = random.Random(0)
ds = load_dataset("parquet", data_files=parquet, split="train").shuffle(seed=0)
kept = 0
with open(out, "w") as f:
    for art in ds:
        paras = [p for p in art["text"].split("\n") if len(p) > 80]
        sents = [s for p in paras for s in split.split(p) if 30 <= len(s) <= 400 and s not in eval_text]
        for s in rng.sample(sents, min(len(sents), 8)):
            f.write(json.dumps({"lang": lang, "text": s, "src": art["url"]}, ensure_ascii=False) + "\n")
            kept += 1
        if kept >= n:
            break
        if kept % 2000 < 8:
            print(f"{lang} {kept}/{n}", flush=True)
print(f"{lang} wrote {kept}")
