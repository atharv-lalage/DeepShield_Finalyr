"""Freeze an editor-disjoint external split and verify downloaded source pairs."""
from collections import Counter, defaultdict
import json
from scripts.paired_sources import ROOT
from scripts.image_data import prepare, save

UNSEEN = "meituan-longcat/LongCat-Image-Edit"


def partition(rows):
    pairs = defaultdict(list)
    for row in rows:
        if row['dataset']=='OpenFake':
            pairs[row['source_ids'][0]].append(row)
            if row['edit_model']==UNSEEN:
                row['dataset']='OpenFake-LongCat'
    if not pairs:
        raise ValueError('No matched source pairs')
    for pair in pairs.values():
        if (len(pair)!=2 or {r["label"] for r in pair}!={"real","fake"}
                or len({r["edit_model"] for r in pair})!=1):
            raise ValueError("Incomplete or mismatched original and edit")
    return rows


def main():
    rows = partition(json.loads((ROOT/'records.json').read_text(encoding='utf8')))
    data = prepare(ROOT,rows,seed=42,external=["FairFace","SyntheticIdentity","OpenFake-LongCat"])
    counts = Counter((r['split'],r['dataset'],r['label']) for r in data['rows'])
    print(counts)
    print("Connected components",len({r["component"] for r in data["rows"]}))
    save(ROOT/'manifest.json',data)


if __name__=='__main__':
    main()
