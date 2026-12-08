# Real-prose train and gold holdout texts: prose.py LANG DATASETS OUTDIR N HOLD
import glob
import json
import random
import sys

import pyarrow.parquet as pq

lang, ds, out, n, hold = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
rng = random.Random(0)
TAGS = {
    "de": ["O", "B-LOC", "I-LOC", "B-LOCderiv", "I-LOCderiv", "B-LOCpart", "I-LOCpart", "B-ORG", "I-ORG", "B-ORGderiv", "I-ORGderiv",
           "B-ORGpart", "I-ORGpart", "B-OTH", "I-OTH", "B-OTHderiv", "I-OTHderiv", "B-OTHpart", "I-OTHpart", "B-PER", "I-PER",
           "B-PERderiv", "I-PERderiv", "B-PERpart", "I-PERpart"],
    "es": ["O", "B-PER", "I-PER", "B-ORG", "I-ORG", "B-LOC", "I-LOC", "B-MISC", "I-MISC"],
    "nl": ["O", "B-PER", "I-PER", "B-ORG", "I-ORG", "B-LOC", "I-LOC", "B-MISC", "I-MISC"],
}
KEEP = {"PER": "PERSON", "LOC": "LOC", "ORG": "ORG"}


def bio(rows):
    for toks, tags in rows:
        text, gold, cur = "", [], None
        for tok, tag in zip(toks, (TAGS[lang][t] for t in tags)):
            start = len(text) + (1 if text else 0)
            text = f"{text} {tok}" if text else tok
            kind = KEEP.get(tag[2:])
            if tag.startswith("I-") and cur and cur[2] == kind:
                cur[1] = len(text)
                continue
            cur = [start, len(text), kind] if tag.startswith("B-") and kind else None
            if cur:
                gold.append(cur)
        yield {"lang": lang, "text": text, "gold": gold}


def parquet(pattern):
    t = pq.read_table(glob.glob(f"{ds}/{pattern}")[0], columns=["tokens", "ner_tags"]).to_pydict()
    return list(zip(t["tokens"], t["ner_tags"]))


def write(name, rows, src):
    with open(f"{out}/{lang}-{name}.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(dict(r, src=src), ensure_ascii=False) + "\n")


if lang == "de":
    train = list(bio(parquet("germeval14/germeval_14/train/*.parquet")))
    write("prose", rng.sample(train, n), "germeval14")
    write("hold", rng.sample(list(bio(parquet("germeval14/germeval_14/test/*.parquet"))), hold), "germeval14")
else:
    wiki = pq.read_table(glob.glob(f"{ds}/wiki-{lang}/*/*.parquet")[0], columns=["text"]).column("text").to_pylist()
    lo = 100 if lang == "zh" else 200
    paras = [p.strip() for t in rng.sample(wiki, n * 3) for p in t.split("\n\n")[:3] if lo <= len(p.strip()) <= 1000]
    conll = lang in TAGS
    picked = rng.sample(paras, n if conll else n + hold)
    write("prose", ({"lang": lang, "text": p, "gold": []} for p in picked[:n]), "wikipedia")
    if conll:
        write("hold", rng.sample(list(bio(parquet(f"conll2002/{lang}/test/*.parquet"))), hold), "conll2002")
    else:
        write("hold", ({"lang": lang, "text": p, "gold": []} for p in picked[n:]), "wikipedia")
