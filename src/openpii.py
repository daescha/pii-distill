# Filters OpenPII train JSONL on stdin to LANGs with gold PERSON/LOC spans: openpii.py OUTDIR N_PER_LANG [LANG...]
import json
import re
import sys

out, n = sys.argv[1], int(sys.argv[2])
MAP = {"GIVENNAME": "PERSON", "SURNAME": "PERSON", "CITY": "LOC", "STREET": "LOC", "BUILDINGNUM": "LOC", "ZIPCODE": "LOC"}
files = {lang: open(f"{out}/{lang}-openpii.jsonl", "w") for lang in sys.argv[3:] or ("en", "de", "es")}
count = dict.fromkeys(files, 0)
for line in sys.stdin:
    r = json.loads(line)
    lang, text = r["language"], r["source_text"]
    if r["split"] != "train" or lang not in files or count[lang] >= n:
        continue
    gold = []
    for s in sorted((s for s in r["privacy_mask"] if s["label"] in MAP), key=lambda s: s["start"]):
        lab = MAP[s["label"]]
        if gold and gold[-1][2] == lab and re.fullmatch(r"[\s,.-]*", text[gold[-1][1] : s["start"]]):
            gold[-1][1] = s["end"]
        else:
            gold.append([s["start"], s["end"], lab])
    files[lang].write(json.dumps({"lang": lang, "text": text, "src": "openpii", "gold": gold}, ensure_ascii=False) + "\n")
    count[lang] += 1
    if all(c >= n for c in count.values()):
        break
print(count, flush=True)
