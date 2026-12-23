"""Select one real LabVIEW recovery per TX/modulation/repeat, with no file deletion."""
import argparse
from pathlib import Path
import json
import hashlib
from collections import Counter


def select(doc):
    assert doc["kind"]=="recovered"
    excluded=list(doc["excluded"])
    rows=[]
    ids=set()
    for r in doc["records"]:
        k=(r["mod"],r["tx"],r["repeat"])
        if k==("16QAM","T4",5):
            excluded.append(dict(r,reason="Excluded by recording ID"))
            continue
        if k==("BPSK","T4",6) and r["stamp"]=="2026-10-21_16-12-35":
            excluded.append(dict(r,reason="Duplicate repeat. Retained 16-11-59 (lower measured decision error)."))
            continue
        if k in ids:
            raise ValueError(f"Duplicate {k}")
        ids.add(k)
        rows.append(r)
    assert len(rows)==479 and ("16QAM","T4",5) not in ids
    return dict(doc,records=rows,excluded=excluded,
                missing=[dict(mod="16QAM",tx="T4",repeat=5,reason="Only two original IQ pairs present")])


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("input",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    doc=select(json.loads(args.input.read_bytes()))
    raw=json.dumps(doc,indent=2).encode()
    args.output.write_bytes(raw)
    print(hashlib.sha256(raw).hexdigest(),len(doc["records"]),sum(r["count"] for r in doc["records"]))
