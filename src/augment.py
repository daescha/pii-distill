# Puts labelled entity strings into structured layouts plus entity-free lines: augment.py CHUNKDIR OUT.spacy N
import glob
import random
import sys

import spacy
from spacy.tokens import DocBin

src, out, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
rng = random.Random(0)
nlp = spacy.blank("en")
ents = {"PERSON": set(), "LOC": set(), "ORG": set()}
for p in sorted(glob.glob(f"{src}/*.spacy")):
    for d in DocBin().from_disk(p).get_docs(nlp.vocab):
        for e in d.ents:
            if e.label_ in ents and 2 < len(e.text) < 50 and "\n" not in e.text:
                ents[e.label_].add(e.text)
pool = {k: sorted(v) for k, v in ents.items()}
KEYS = {
    "PERSON": ["Name", "Full Name", "Customer", "Account Holder", "Contact", "Prepared by", "Signed", "Beneficiary", "Employee", "Applicant"],
    "LOC": ["City", "Address", "Location", "Country", "Branch", "Place of Birth", "Region", "Office"],
    "ORG": ["Company", "Employer", "Bank", "Issuer", "Organization", "Institution", "Vendor", "Counterparty", "Insurer"],
}
WORDS = ("Total Net Gross Annual Monthly Account Policy Service Customer Loan Property Payment Risk Equity Asset Liability Summary "
         "Report Agreement Party Company Corporation Provider Holder Insured Borrower Lender Support Ticket Request Balance "
         "Statement Priority Status Category Product Plan Fund Strategy Overview Terms Conditions Notice Section Schedule "
         "Confidential Information Fee Rate Income Expenses Tax Claim Review Details Contract Invoice Order Shipment").split()
FILL = ["2021-03-04", "USD 12,500.00", "ACC-889102", "approved", "N/A", "+1 555 0102", "Q3", "1,250", "pending", "EUR"]


def pick(label):
    t = rng.choice(pool[label])
    return t.upper() if rng.random() < 0.15 else t


def kv():
    parts = []
    for _ in range(rng.randint(2, 6)):
        if rng.random() < 0.5:
            lab = rng.choice(list(KEYS))
            parts.append((f"{rng.choice(KEYS[lab])}: ", (pick(lab), lab)))
        else:
            parts.append((f"{phrase()}: {rng.choice([rng.choice(FILL), phrase()])}", None))
    return parts, "\n"


def csv():
    labs = rng.sample(list(KEYS) * 2, rng.randint(2, 4))
    rows = []
    for _ in range(rng.randint(1, 4)):
        row = [(rng.choice(FILL) + ",", None)]
        for lab in labs:
            row.append(("", (pick(lab), lab)))
            row.append((",", None))
        row[-1] = ("\n", None)
        rows += row
    return rows, ""


def letter():
    p, o, l = pick("PERSON"), pick("ORG"), pick("LOC")
    return [("Dear ", (p, "PERSON")), (",\n\nThank you for choosing ", (o, "ORG")), (". Our office in ", (l, "LOC")),
            (" will contact you.\n\nSincerely,\n", (pick("PERSON"), "PERSON")), ("\n", (o, "ORG"))], ""


def phrase():
    return " ".join(rng.sample(WORDS, rng.randint(1, 3)))


def negative():
    lines = []
    for _ in range(rng.randint(2, 6)):
        k, v = phrase(), rng.choice([phrase(), phrase().upper(), rng.choice(FILL), "The " + phrase().lower()])
        lines.append((rng.choice([f"{k}: {v}", f"**{k}**", f"- {k}: {v}", f"{k.upper()}", f"The {k} {v.lower()}."]), None))
    return lines, "\n"


def heading():
    lab = rng.choice(list(KEYS))
    return [(rng.choice(["Report: ", "Re: ", "Subject: ", "**", "Summary - ", ""]), (pick(lab), lab)),
            (rng.choice([" Annual Review", " Statement", "**", " Update", ""]) + "\n", None)], ""


db = DocBin()
for _ in range(n):
    parts, sep = rng.choice([kv, kv, csv, letter, heading, negative, negative])()
    text, spans = "", []
    for pre, ent in parts:
        text += pre
        if ent:
            spans.append((len(text), len(text) + len(ent[0]), ent[1]))
            text += ent[0]
        text += sep
    doc = nlp.make_doc(text)
    ss = [doc.char_span(s, e, lab) for s, e, lab in spans]
    doc.ents = spacy.util.filter_spans([s for s in ss if s is not None])
    db.add(doc)
db.to_disk(out)
print(f"wrote {n} docs from {sum(map(len, pool.values()))} entity strings")
