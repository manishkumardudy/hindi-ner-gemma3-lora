"""Validate assignment predictions without bundling held-out test labels.

By default, checks the required 867-row submission shape. If a local assignment
copy of data/test.jsonl is available, pass --test to also compare row counts.
"""
import argparse
import json
from pathlib import Path

ALLOWED = {"PER", "ORG", "LOC"}
DEFAULT_EXPECTED_ROWS = 867


def read_jsonl(path: str):
    rows = []
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            if not line.strip():
                raise ValueError(f"Blank line at {i}")
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at line {i}: {exc}") from exc
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--predictions", default="predictions.jsonl")
    ap.add_argument("--expected-rows", type=int, default=DEFAULT_EXPECTED_ROWS)
    ap.add_argument(
        "--test",
        default=None,
        help="Optional local gold test JSONL; do not commit this held-out file publicly.",
    )
    args = ap.parse_args()

    predictions = read_jsonl(args.predictions)
    expected = args.expected_rows
    if args.test:
        test_rows = read_jsonl(args.test)
        expected = len(test_rows)

    if len(predictions) != expected:
        raise SystemExit(
            f"FAIL: predictions={len(predictions)} expected_rows={expected}"
        )

    for row_number, prediction in enumerate(predictions, 1):
        if (
            not isinstance(prediction, dict)
            or set(prediction) != {"entities"}
            or not isinstance(prediction["entities"], list)
        ):
            raise SystemExit(f"FAIL: line {row_number} top-level schema")

        for entity_number, entity in enumerate(prediction["entities"], 1):
            if (
                not isinstance(entity, dict)
                or set(entity) != {"text", "type"}
                or not isinstance(entity["text"], str)
                or not entity["text"].strip()
                or entity["type"] not in ALLOWED
            ):
                raise SystemExit(
                    f"FAIL: line {row_number}, entity {entity_number} schema"
                )

    print(
        f"PASS: {len(predictions)} predictions; valid JSON and strict PER/ORG/LOC schema."
    )
    if args.test:
        print("PASS: prediction row count matches the supplied local test file.")


if __name__ == "__main__":
    main()
