"""Scorer. A prediction matches a gold entity when type and normalised text (NFC, zero-width
characters removed, whitespace collapsed) are equal. Matching is one-to-one per sentence
(multiset): an entity occurring twice must be predicted twice; extra copies are false positives.

  python evaluate.py --base preds/base.raw.jsonl --ft preds/ft42.raw.jsonl --errors errors.csv
"""
import argparse, csv, json, random
from collections import Counter
from common import *


def bag(entities):
    return Counter((e["type"], norm(e["text"])) for e in entities)


def count(gold, pred):
    """Per type: [true positives, predicted, gold]."""
    tp = gold & pred
    return {t: [sum(v for k, v in c.items() if k[0] == t) for c in (tp, pred, gold)]
            for t in TYPES}


def prf(tp, np_, ng):
    p, r = tp / np_ if np_ else 0.0, tp / ng if ng else 0.0
    return p, r, 2 * p * r / (p + r) if p + r else 0.0


def total(counts, idx, types=TYPES):
    return [sum(counts[i][t][j] for i in idx for t in types) for j in range(3)]


def score(golds, raws, lenient):
    parsed = [parse_output(x, lenient) for x in raws]
    counts = [count(g, bag(p)) for g, (p, _) in zip(golds, parsed)]
    idx = range(len(golds))
    table = {t: prf(*total(counts, idx, [t])) for t in TYPES}
    table["overall"] = prf(*total(counts, idx))
    invalid = sum(not ok for _, ok in parsed) / len(parsed)
    return table, invalid, counts, [bag(p) for p, _ in parsed]


def bootstrap(a, b=None, n=2000, seed=0):
    """95% CI for F1 of a, or for F1(a) - F1(b) with the same resampled sentences (paired)."""
    rng, size, vals = random.Random(seed), len(a), []
    for _ in range(n):
        idx = rng.choices(range(size), k=size)
        v = prf(*total(a, idx))[2]
        if b is not None:
            v -= prf(*total(b, idx))[2]
        vals.append(v)
    vals.sort()
    return round(vals[int(0.025 * n)], 4), round(vals[int(0.975 * n)], 4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", default="data/test.jsonl")
    ap.add_argument("--base", required=True)
    ap.add_argument("--ft", required=True)
    ap.add_argument("--errors")
    a = ap.parse_args()
    rows = read_jsonl(a.gold)
    golds = [bag(json.loads(r["output"])["entities"]) for r in rows]
    raws = {n: [x["raw"] for x in read_jsonl(p)] for n, p in (("base", a.base), ("ft", a.ft))}
    assert all(len(v) == len(rows) for v in raws.values()), "row count mismatch"

    for lenient in (False, True):
        print(f"\n=== {'lenient' if lenient else 'STRICT (primary)'} ===")
        res = {n: score(golds, v, lenient) for n, v in raws.items()}
        for n, (table, invalid, counts, _) in res.items():
            print(f"{n}: invalid JSON {invalid:.2%} (scored as no predictions)")
            for t, (p, r, f) in table.items():
                print(f"  {t:8s} P {p:.4f}  R {r:.4f}  F1 {f:.4f}")
            print("  overall F1 95% CI", bootstrap(counts))
        print("F1 gain (ft - base) 95% CI", bootstrap(res["ft"][2], res["base"][2]))
        if not lenient and a.errors:
            preds = res["ft"][3]
            with open(a.errors, "w", newline="", encoding="utf-8-sig") as f:
                w = csv.writer(f)
                w.writerow(["row", "sentence", "missed", "spurious", "raw", "category"])
                wrong = [i for i in range(len(rows)) if golds[i] != preds[i]]
                for i in random.Random(0).sample(wrong, min(50, len(wrong))):
                    w.writerow([i, rows[i]["sentence"], list((golds[i] - preds[i]).elements()),
                                list((preds[i] - golds[i]).elements()), raws["ft"][i], ""])


if __name__ == "__main__":
    main()
