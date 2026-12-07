# Agreement of a spaCy NER model with GLiNER labels per entity: agree.py MODEL CHUNKDIR [MODEL ...]
import glob
import sys

import spacy
from spacy.tokens import DocBin

MAP = {"PERSON": "PERSON", "PER": "PERSON", "LOC": "LOC", "GPE": "LOC", "FAC": "LOC", "ORG": "ORG"}
*models, chunks = sys.argv[1:]
for m in models:
    nlp = spacy.load(m, exclude=["parser", "lemmatizer", "tagger", "attribute_ruler", "tok2vec", "senter"])
    gold = [d for p in sorted(glob.glob(f"{chunks}/*.spacy")) for d in DocBin().from_disk(p).get_docs(nlp.vocab)]
    tp, fp, fn = {}, {}, {}
    for g, p in zip(gold, nlp.pipe(d.text for d in gold)):
        gs = {(e.start_char, e.end_char, MAP[e.label_]) for e in g.ents if e.label_ in MAP}
        ps = {(e.start_char, e.end_char, MAP[e.label_]) for e in p.ents if e.label_ in MAP}
        for lab in ("PERSON", "LOC", "ORG"):
            G, P = {x for x in gs if x[2] == lab}, {x for x in ps if x[2] == lab}
            tp[lab] = tp.get(lab, 0) + len(G & P)
            fp[lab] = fp.get(lab, 0) + len(P - G)
            fn[lab] = fn.get(lab, 0) + len(G - P)
    for lab in ("PERSON", "LOC", "ORG"):
        r, pr = tp[lab] / max(1, tp[lab] + fn[lab]), tp[lab] / max(1, tp[lab] + fp[lab])
        print(f"{m} {lab:6} recall {r:.3f} precision {pr:.3f} f1 {2 * r * pr / max(1e-9, r + pr):.3f} gold {tp[lab] + fn[lab]}")
