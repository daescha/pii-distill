# OpenPII gold PERSON/LOC replace GLiNER's; GLiNER ORG and base labels stay: gold.py IN.jsonl CHUNKDIR OUT.spacy
import glob
import json
import sys

import spacy
from spacy.tokens import DocBin
from spacy.util import filter_spans

src, chunks, out = sys.argv[1], sys.argv[2], sys.argv[3]
golds = [json.loads(l)["gold"] for l in open(src)]
vocab = spacy.blank("en").vocab
docs = [d for p in sorted(glob.glob(f"{chunks}/*.spacy")) for d in DocBin().from_disk(p).get_docs(vocab)]
db, dropped = DocBin(), 0
for doc, gold in zip(docs, golds):
    spans = [doc.char_span(s, e, lab, alignment_mode="expand") for s, e, lab in gold]
    dropped += sum(s is None for s in spans)
    spans = [s for s in spans if s is not None]
    keep = [e for e in doc.ents if e.label_ not in ("PERSON", "LOC") and not any(e.start < s.end and s.start < e.end for s in spans)]
    doc.ents = filter_spans(spans + keep)
    db.add(doc)
db.to_disk(out)
print(f"wrote {len(docs)} docs, dropped {dropped} unaligned gold spans")
