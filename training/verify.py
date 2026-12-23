"""Compare the independently created local and A800 indexes and shard digests."""
import argparse
from collections import Counter
import json
from pathlib import Path


def verify(root, reference):
    ref = json.loads(reference.read_text())
    manifest = root / "manifest.json"
    if manifest.is_file():
        assert json.loads(manifest.read_text()) == ref, "manifest mismatch"
    seen = set()
    groups = {}
    counts = Counter()
    for r in ref["records"]:
        path = root / r["file"]
        meta = path.with_suffix(".json")
        if not manifest.is_file() and not meta.is_file():
            continue
        if json.loads(meta.read_text()) != r:
            raise ValueError(f"Shard mismatch: {path}")
        if r["sha256"] in seen:
            raise ValueError(f"Duplicate recording: {path}")
        seen.add(r["sha256"])
        key = r["tx"], r["mod"], r["repeat"]
        if groups.setdefault(key, r["split"]) != r["split"]:
            raise ValueError(f"Split leak: {path}")
        counts[r["split"]] += r["count"]
    print(f'{len(seen)}/{len(ref["records"])} matched', dict(counts))
    if not manifest.is_file():
        print("In progress")
    return len(seen)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("reference", type=Path)
    args = p.parse_args()
    verify(args.root, args.reference)
