"""Check the lists of training data: no judged scroll in them, and the lists agree with each other.

Run: python tests/check_training_data.py
"""
import csv
import os
import sys

JUDGED = ("PHerc0125", "PHerc0191", "PHerc0211", "PHerc0257", "PHerc0268", "PHerc0358",
          "PHerc0800", "PHerc0813", "PHerc0826", "PHerc1203", "PHerc1218", "PHerc1447", "PHerc1545")


def main():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    with open(os.path.join(root, "training", "cubes.csv"), newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    with open(os.path.join(root, "training_segments.txt"), encoding="utf-8") as f:
        segments = f.read().split()
    train = [r for r in rows if r["split"] == "train"]
    scrolls = {r["scroll"] for r in train}
    bad = [r["id"] for r in rows if any(j in r["scroll"] + " " + r["volume"] for j in JUDGED)]
    bad += [s for s in segments if s.startswith(JUDGED)]
    agree = (all(r["volume"].split("/")[0] == r["scroll"] for r in rows) and len({r["id"] for r in rows}) == len(rows)
             and {s.split("__")[0] for s in segments} == scrolls)
    print(f"training cubes: {len(train)}, from {sorted(scrolls)}")
    print(f"cubes only for scoring: {len(rows) - len(train)}, from {sorted({r['scroll'] for r in rows if r['split'] != 'train'})}")
    print(f"training segments: {len(segments)}")
    print(f"cubes or segments of a judged scroll: {len(bad)}")
    print(f"the lists agree with each other: {'yes' if agree else 'NO'}")
    ok = bool(train) and agree and not bad
    print("CHECK PASS" if ok else "CHECK FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
