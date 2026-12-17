"""Audit the data, apply cleaning rules (counted), write train/val/test JSONL."""
import argparse, json, random, re
from collections import Counter, defaultdict
from common import *

EDGE = {"का", "की", "के", "ने", "में", "को", "से", "पर", "और", "तथा", "व", "।", ",", ".", "'", '"',
        "(", ")", "-", ":"}


def devanagari_share(words):
    letters = [c for w in words for c in w if c.isalpha()]
    return sum("\u0900" <= c <= "\u097f" for c in letters) / len(letters) if letters else 0.0


def basic_ok(r):
    return bool(r["words"]) and len(r["words"]) == len(r["ner"]) and all(0 <= t < 7 for t in r["ner"])


def audit(data):
    rep = {}
    keys = {s: [dedup_key(r["words"]) for r in rows] for s, rows in data.items()}
    for s, rows in data.items():
        ok = [r for r in rows if basic_ok(r)]
        rep[s] = {
            "rows": len(rows), "malformed": len(rows) - len(ok),
            "duplicate_rows_within_split": len(rows) - len(set(keys[s])),
            "no_entity_rows": sum(not any(r["ner"]) for r in ok),
            "entities": Counter(t for r in ok for _, _, t in spans(r["ner"])),
            "orphan_I_tags": sum(
                TAGS[t].startswith("I-") and (i == 0 or TAGS[r["ner"][i - 1]][2:] != TAGS[t][2:])
                for r in ok for i, t in enumerate(r["ner"])),
        }
    for a, b in [("train", "validation"), ("train", "test"), ("validation", "test")]:
        common = set(keys[a]) & set(keys[b])
        rep[f"overlap_{a}_{b}"] = {"unique_sentences": len(common),
                                   f"{a}_rows_affected": sum(k in common for k in keys[a])}
    return rep


def build_lexicon(rows, min_count, purity):
    """Surfaces (from TRAIN only) that are nearly always one type when tagged."""
    typed, total = defaultdict(Counter), Counter()
    for r in rows:
        for s, e, t in spans(r["ner"]):
            typed[" ".join(r["words"][s:e])][t] += 1
    for r in rows:  # count every occurrence, tagged or not
        w = r["words"]
        for n in (1, 2, 3):
            for i in range(len(w) - n + 1):
                g = " ".join(w[i:i + n])
                if g in typed:
                    total[g] += 1
    lex, always = {}, {}
    for g, c in typed.items():
        best, k = c.most_common(1)[0]
        n = sum(c.values())
        if n >= min_count and k / n >= purity and len(g) > 2:
            lex[g] = best                      # reliable type
            if n / max(total[g], 1) >= purity:
                always[g] = best               # reliably an entity too
    return lex, always


def clean(rows, blocked, lex, always, stats, examples):
    groups = defaultdict(set)
    for r in rows:
        groups[dedup_key(r["words"])].add(tuple(r["ner"]))
    seen, out = set(), []

    def note(rule, r):
        stats[rule] += 1
        if len(examples[rule]) < 5:
            examples[rule].append({"sentence": " ".join(r["words"]),
                                   "labels": to_entities(r["words"], spans(r["ner"]))})

    for r in rows:
        w, key = r["words"], dedup_key(r["words"])
        if devanagari_share(w) < 0.5:
            note("drop_not_mostly_devanagari", r); continue
        if not 3 <= len(w) <= 80:
            note("drop_length_outside_3_80", r); continue
        if key in blocked:
            note("drop_overlaps_val_or_test", r); continue
        if len(groups[key]) > 1:
            note("drop_duplicate_with_conflicting_labels", r); continue
        if key in seen:
            note("drop_exact_duplicate", r); continue
        seen.add(key)
        fixed, bad = [], False
        for s, e, t in spans(r["ner"]):
            old = (s, e)
            while s < e and w[s] in EDGE:
                s += 1
            while e > s and w[e - 1] in EDGE:
                e -= 1
            if (s, e) != old:
                note("fix_trim_postposition_or_punct_at_edge", r)
            if s == e:
                continue
            surface = " ".join(w[s:e])
            if not any(c.isalpha() for c in surface):
                note("fix_remove_digit_or_symbol_only_entity", r); continue
            if surface in lex and lex[surface] != t:
                note("fix_retype_to_corpus_majority", r); t = lex[surface]
            fixed.append([s, e, t])
        covered = {i for s, e, _ in fixed for i in range(s, e)}
        for n in (1, 2, 3):
            for i in range(len(w) - n + 1):
                if " ".join(w[i:i + n]) in always and not covered & set(range(i, i + n)):
                    bad = True
        if bad:
            note("drop_likely_missed_entity", r); continue
        out.append({"words": w, "spans": fixed})
    return out


def sample(rows, n, neg_frac, seed):
    rng = random.Random(seed)
    pos = [r for r in rows if r["spans"]]
    neg = [r for r in rows if not r["spans"]]
    k_neg = min(int(n * neg_frac), len(neg))
    out = rng.sample(pos, min(n - k_neg, len(pos))) + rng.sample(neg, k_neg)
    rng.shuffle(out)
    return out


def final(rows):
    return [{"sentence": " ".join(r["words"]),
             "output": to_json(to_entities(r["words"], r["spans"]))} for r in rows]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip_path")
    ap.add_argument("--n_train", type=int, default=12000)
    ap.add_argument("--n_val", type=int, default=1000)
    ap.add_argument("--pool", type=int, default=300000)
    ap.add_argument("--neg_frac", type=float, default=0.25)
    ap.add_argument("--min_count", type=int, default=20)
    ap.add_argument("--purity", type=float, default=0.9)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    data = load_raw(zip_path=a.zip_path)
    report = {"args": vars(a), "audit": audit(data)}
    test_keys = {dedup_key(r["words"]) for r in data["test"]}
    val_keys = {dedup_key(r["words"]) for r in data["validation"]}

    train = [r for r in data["train"] if basic_ok(r)]
    pool = random.Random(a.seed).sample(train, min(a.pool, len(train)))
    lex, always = build_lexicon(pool, a.min_count, a.purity)
    stats, examples = Counter(), defaultdict(list)
    cleaned = clean(pool, test_keys | val_keys, lex, always, stats, examples)

    # Ablation: same size, same no-entity share, no label cleaning (leakage removal kept).
    raw = [{"words": r["words"], "spans": spans(r["ner"])} for r in pool
           if dedup_key(r["words"]) not in test_keys | val_keys]

    vstats, vex = Counter(), defaultdict(list)
    val = clean([r for r in data["validation"] if basic_ok(r)], test_keys, lex, always, vstats, vex)

    train_clean = sample(cleaned, a.n_train, a.neg_frac, a.seed)
    write_jsonl("data/train.jsonl", final(train_clean))
    write_jsonl("data/train_unfiltered.jsonl", final(sample(raw, a.n_train, a.neg_frac, a.seed)))
    write_jsonl("data/val.jsonl", final(random.Random(a.seed).sample(val, min(a.n_val, len(val)))))
    # Test is never filtered.
    write_jsonl("data/test.jsonl", final([{"words": r["words"], "spans": spans(r["ner"])}
                                          for r in data["test"]]))
    report.update(pool_rows=len(pool), lexicon_size=len(lex), always_entity_size=len(always),
                  train_rules=stats, rows_after_cleaning=len(cleaned),
                  train_rows_written=len(train_clean), val_rules=vstats, rule_examples=examples)
    with open("data/data_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(json.dumps({k: v for k, v in report.items() if k != "rule_examples"},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
