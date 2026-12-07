# Merges chunk DocBins and splits them into train and dev: split.py CHUNKDIR TRAIN.spacy DEV.spacy DEV_SIZE
import glob
import sys

import spacy
from spacy.tokens import DocBin

src, train, dev, n = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
vocab = spacy.blank("en").vocab
docs = [d for p in sorted(glob.glob(f"{src}/*.spacy")) for d in DocBin().from_disk(p).get_docs(vocab)]
DocBin(docs=docs[n:]).to_disk(train)
DocBin(docs=docs[:n]).to_disk(dev)
print(f"train {len(docs) - n} dev {n}")
