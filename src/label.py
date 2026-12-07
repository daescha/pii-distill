# GLiNER PERSON/LOC/ORG plus the base model's other labels into a DocBin: label.py IN.jsonl BASE OUT.spacy THRESHOLD
import json
import sys
import time

import spacy
import torch
from gliner import GLiNER
from spacy.tokens import DocBin
from spacy.util import filter_spans

src, base, out, thr = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4])
torch.set_num_threads(8)
LABELS = {"person": "PERSON", "location": "LOC", "organization": "ORG"}
OURS = {"PERSON", "PER", "LOC", "GPE", "FAC", "ORG"}
nlp = spacy.load(base, exclude=["parser", "lemmatizer"])
gl = GLiNER.from_pretrained("urchade/gliner_multi-v2.1")
texts = [json.loads(l)["text"] for l in open(src)]
db = DocBin(store_user_data=False)
t0 = time.time()
for i in range(0, len(texts), 32):
    batch = texts[i : i + 32]
    preds = gl.inference(batch, list(LABELS), threshold=thr, batch_size=32)
    for doc, ents in zip(nlp.pipe(batch), preds):
        spans = [doc.char_span(e["start"], e["end"], LABELS[e["label"]], alignment_mode="expand") for e in ents]
        spans = [s for s in spans if s is not None]
        keep = [e for e in doc.ents if e.label_ not in OURS and not any(e.start < s.end and s.start < e.end for s in spans)]
        doc.ents = filter_spans(spans + keep)
        db.add(doc)
    if i % 640 == 0:
        print(f"{i + len(batch)}/{len(texts)} {time.time() - t0:.0f}s", flush=True)
db.to_disk(out)
print(f"wrote {len(db)} docs to {out}")
