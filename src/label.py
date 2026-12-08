# GLiNER PERSON/LOC/ORG plus base-model labels, one DocBin per chunk: label.py IN.jsonl BASE OUTDIR THR START END
import json
import os
import re
import sys
import time

import spacy
import torch
from gliner import GLiNER
from spacy.tokens import DocBin
from spacy.util import filter_spans

src, base, out, thr = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4])
start, end = int(sys.argv[5]), int(sys.argv[6])
CHUNK = 320
os.makedirs(out, exist_ok=True)
torch.set_num_threads(os.cpu_count())
OURS = {"PERSON", "PER", "LOC", "GPE", "FAC", "ORG"}
nlp = spacy.load(base, exclude=["parser", "lemmatizer"])
per = "PER" if "ner" in nlp.pipe_names and "PER" in nlp.get_pipe("ner").labels else "PERSON"
LABELS = {"person": per, "location": "LOC", "organization": "ORG"}
gl = GLiNER.from_pretrained("urchade/gliner_multi-v2.1")
ZH = nlp.lang == "zh"
if ZH:  # GLiNER splits words on whitespace; Chinese words come from the pipeline's jieba tokenizer instead
    gl.data_processor.words_splitter = lambda t: ((w.text, w.idx, w.idx + len(w)) for w in nlp.make_doc(t) if not w.is_space)


def windows(text, words=200):
    starts = [w.idx for w in nlp.make_doc(text) if not w.is_space] if ZH else [m.start() for m in re.finditer(r"\S+", text)]
    marks = starts[::words] + [len(text)]
    return [(marks[i], text[marks[i] : marks[i + 1]]) for i in range(len(marks) - 1)] or [(0, text)]


def gliner(batch):
    wins = [(i, off, w) for i, t in enumerate(batch) for off, w in windows(t)]
    preds = gl.inference([w for _, _, w in wins], list(LABELS), threshold=thr, batch_size=32)
    out = [[] for _ in batch]
    for (i, off, _), ents in zip(wins, preds):
        out[i] += [dict(e, start=e["start"] + off, end=e["end"] + off) for e in ents]
    return out


texts = [json.loads(l)["text"] for l in open(src)][:end]
t0 = time.time()
for c in range(start, len(texts), CHUNK):
    path = f"{out}/{c:06d}.spacy"
    if os.path.exists(path):
        continue
    db = DocBin(store_user_data=False)
    batch = texts[c : c + CHUNK]
    preds = gliner(batch)
    for doc, ents in zip(nlp.pipe(batch), preds):
        spans = [doc.char_span(e["start"], e["end"], LABELS[e["label"]], alignment_mode="expand") for e in ents]
        spans = [s for s in spans if s is not None]
        keep = [e for e in doc.ents if e.label_ not in OURS and not any(e.start < s.end and s.start < e.end for s in spans)]
        doc.ents = filter_spans(spans + keep)
        db.add(doc)
    db.to_disk(path + ".tmp")
    os.replace(path + ".tmp", path)
    print(f"{c + len(batch)}/{len(texts)} {time.time() - t0:.0f}s", flush=True)
print(f"done {start}..{len(texts)} in {out}")
