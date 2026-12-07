# Gretel train docs minus eval docs, plus deduplicated Enron mail split by mailbox: corpus_pii.py RAWDIR EVAL OUTDIR N
import glob
import gzip
import hashlib
import json
import random
import re
import sys

import pyarrow.parquet as pq

raw, eval_path, out, n = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
rng = random.Random(0)
evals = {json.loads(l)["text"] for l in gzip.open(eval_path, "rt")}
LANG = {"English": "en", "German": "de", "Spanish": "es", "French": "fr", "France": "fr", "Italian": "it", "Dutch": "nl", "Swedish": "sv"}


def units(text, limit=1000):
    buf = ""
    for para in re.split(r"\n\s*\n", text):
        para = para.strip()
        if buf and len(buf) + len(para) > limit:
            yield buf
            buf = ""
        buf = f"{buf}\n\n{para}" if buf else para[: limit * 2]
    if buf:
        yield buf


def write(name, rows):
    with open(f"{out}/{name}.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(name, len(rows), flush=True)


for path in sorted(glob.glob(f"{raw}/gretel-*_train.parquet")):
    rows = pq.read_table(path, columns=["language", "generated_text"]).to_pylist()
    lang = LANG[path.split("gretel-")[1].split("_")[0]]
    docs = [r["generated_text"] for r in rows if LANG.get(r["language"]) == lang and r["generated_text"] not in evals]
    rng.shuffle(docs)
    us = [{"lang": lang, "text": u, "src": "gretel"} for d in docs for u in units(d) if len(u) >= 40]
    print(lang, "gretel docs", len(docs), "excluded", len(rows) - len(docs), flush=True)
    write(f"{lang}-gretel", us[:n])

cut = re.compile(r"^(-{3,}.*Original Message|-{3,} Forwarded|From:|To:|\s*>|On .* wrote:)", re.M)
seen, mails = set(), {}
for path in sorted(glob.glob(f"{raw}/enron-*.parquet")):
    for r in pq.read_table(path, columns=["subject", "body", "file_name"]).to_pylist():
        body = cut.split(r["body"] or "")[0].strip()
        key = hashlib.sha1(re.sub(r"\s+", " ", body).lower().encode()).digest()
        if not 80 <= len(body) <= 4000 or key in seen:
            continue
        seen.add(key)
        text = f"Subject: {r['subject']}\n\n{body}" if r["subject"] else body
        mails.setdefault(r["file_name"].split("/")[0], []).append(text)
boxes = sorted(mails)
rng.shuffle(boxes)
hold = set(boxes[: max(1, len(boxes) // 10)])
for name, keep in (("en-enron-train", lambda b: b not in hold), ("en-enron-hold", lambda b: b in hold)):
    us = [{"lang": "en", "text": u, "src": "enron"} for b in boxes if keep(b) for m in mails[b] for u in units(m)]
    rng.shuffle(us)
    write(name, us[: n if "train" in name else 600])
