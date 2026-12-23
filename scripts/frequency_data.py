"""Prepare fresh source-disjoint experiments, excluding earlier study matches."""
from collections import Counter, defaultdict
import json
from pathlib import Path

from scripts.image_data import prepare, save, inspect_image
from scripts.paired_manifest import partition

ROOT=Path("data/raw/frequency-v1")


def main():
    old=[]
    for folder in ("portrait-pilot","paired-v1","smoke"):
        old.extend(json.loads((ROOT.parent/folder/"manifest.json").read_text(encoding="utf8"))["rows"])
    known = {r["source"] for r in old}
    ids = {s for r in old for field in ("identity_ids","source_ids") for s in r.get(field,[])}
    hashes = {r["dhash"] for r in old}
    records=json.loads((ROOT/"records.json").read_text(encoding="utf8"))
    groups=defaultdict(list)
    for row in records:
        groups[row["source"]].append(row)
    rows=[]
    excluded=[]
    for source,items in groups.items():
        related={s for r in items for field in ("identity_ids","source_ids") for s in r.get(field,[])}
        if source in known or related.intersection(ids):
            excluded.append(source)
            continue
        details=[inspect_image(ROOT/r["path"]) for r in items]
        if len({d["pixels"] for d in details})!=len(items) or any(
                (d["dhash"] ^ h).bit_count()<=3 for d in details for h in hashes):
            excluded.append(source)
            continue
        rows.extend(items)

    # Keep each dataset separate. Reserve a disjoint set of portraits for stress tests.
    seen=Counter()
    for row in rows:
        if row["dataset"]=="FairFace":
            group=row["group"]
            seen[group]+=1
            if seen[group] <= (20 if group=="Indian" else 5):
                row["dataset"]="FairFace-development"
        elif row["dataset"]=="SyntheticIdentity":
            seen["generated"]+=1
            if seen["generated"]<=50:
                row["dataset"]="SyntheticIdentity-development"
    # Select an entire editor before learning or scoring. Some public pages may be unavailable.
    rows=partition(rows)
    reserved=["FairFace","SyntheticIdentity"]
    if any(r["dataset"]=="OpenFake-LongCat" for r in rows):
        reserved.append("OpenFake-LongCat")
    else:
        for r in rows:
            if r.get("edit_model")=="black-forest-labs/FLUX.2-dev":
                r["dataset"]="OpenFake-FLUX-dev"
        reserved.append("OpenFake-FLUX-dev")
    data=prepare(ROOT,rows,seed=42,external=reserved)
    print("Excluded origins",len(excluded))
    print(Counter((r["split"],r["dataset"],r["label"]) for r in data["rows"]))
    print("Indian annotation counts",Counter(r["split"] for r in data["rows"] if r.get("group")=="Indian"))
    save(ROOT/"excluded.json",excluded)
    save(ROOT/"manifest.json",data)


if __name__=="__main__":
    main()
