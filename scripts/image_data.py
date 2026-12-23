"""Prepare and verify leakage-aware, relocatable still-image manifests."""
import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image, ImageOps


def digest(data):
    return hashlib.sha256(data).hexdigest()


def fingerprint(obj):
    return digest(json.dumps(obj, sort_keys=True, allow_nan=False).encode())


def inspect_image(path):
    raw = digest(path.read_bytes())
    with Image.open(path) as im:
        if im.format not in {"PNG", "JPEG", "WEBP", "GIF"} or getattr(im, "is_animated", False):
            raise ValueError(f"Expected a single supported still: {path}")
        if im.width * im.height > 40000000:
            raise ValueError(f"Oversized image: {path}")
        rgb = ImageOps.exif_transpose(im).convert("RGB")
        pixels = digest(str(rgb.size).encode() + rgb.tobytes())
        grey = rgb.convert("L").resize((9, 8), Image.Resampling.LANCZOS)
        bits = [grey.getpixel((x,y)) > grey.getpixel((x+1,y)) for y in range(8) for x in range(8)]
        dhash = sum(int(bit) << i for i, bit in enumerate(bits))
    return dict(sha256=raw, pixels=pixels, dhash=dhash)


def required(row, keys):
    for key in keys.split():
        if not isinstance(row.get(key), str) or not row[key].strip() or row[key] != row[key].strip():
            raise ValueError(f"Missing or invalid {key}: {row.get('path')}")


def prepare(root, records, seed=42, external=()):
    """Union transitive links BEFORE assignment. Never split a component."""
    rows = []
    paths, truth, owners, parents = set(), {}, {}, {}
    bands = defaultdict(set)

    def find(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    def join(i, j):
        a, b = sorted([find(i), find(j)])
        parents[b] = a

    for record in records:
        required(record, "path dataset version source license label label_source kind")
        reserved = {"sha256","pixels","dhash","component","split","fake_score","vit","siglip",
                    "face_detected","legacy_index_zero"}
        if reserved.intersection(record):
            raise ValueError("Input contains reserved or preassigned fields")
        row = dict(record)
        if row["label"] not in ("fake", "real"):
            raise ValueError("Use explicit fake/real labels")
        for key in ("identity_ids", "source_ids"):
            ids = row.setdefault(key, [])
            if not isinstance(ids, list) or any(not isinstance(x,str) or not x.strip() or x.strip()!=x for x in ids):
                raise ValueError(f"Invalid {key}")
            row[key] = sorted(set(ids))
        if "group" in row:
            required(row, "group annotation_source")
            if row.get("verified_annotation") is not True:
                raise ValueError("Unverified group annotation")
        path = (root / row["path"]).resolve()
        if Path(row["path"]).is_absolute() or not path.is_relative_to(root.resolve()) or path in paths:
            raise ValueError(f"Duplicate or unsafe path: {path}")
        paths.add(path)
        row.update(inspect_image(path))
        if row.get("expected_sha256", row["sha256"]) != row["sha256"]:
            raise ValueError(f"Source checksum mismatch: {path}")
        if truth.setdefault(row["pixels"], row["label"]) != row["label"]:
            raise ValueError(f"Conflicting labels for identical pixels: {path}")
        rows.append(row)

    rows.sort(key=lambda r: r["path"])
    for i, row in enumerate(rows):
        parents[i] = i
        keys = [("pixels", row["pixels"]), ("sha256", row["sha256"]), ("source", row["source"])]
        for field in ("identity_ids", "source_ids"):
            keys.extend((field, value) for value in row[field])
        for key in keys:
            join(i, owners.setdefault(key, i))
        # Four 16-bit bands guarantee a candidate for <=3 differing bits.
        h = row["dhash"]
        for shift in range(0,64,16):
            bucket = bands[shift, (h >> shift) & 65535]
            for other in bucket:
                if (other ^ h).bit_count() <= 3:
                    join(i, owners["hash",other])
            bucket.add(h)
        owners["hash",h] = i

    external = sorted(set(external))
    if set(external) - {r["dataset"] for r in rows}:
        raise ValueError("Unknown external dataset")
    components = defaultdict(list)
    for i,row in enumerate(rows):
        components[find(i)].append(row)
    internal = []
    for group in components.values():
        key = fingerprint([seed, sorted(r["sha256"] for r in group)])
        for row in group:
            row["component"] = key
        if any(r["dataset"] in external for r in group):
            for row in group:
                row["split"] = "external" if row["dataset"] in external else "quarantine"
        else:
            internal.append((key,group))
    # Largest components first. Fill the largest proportional class deficits.
    totals = Counter(r["label"] for _,g in internal for r in g)
    counts = defaultdict(Counter)
    ratios = {"train": .70, "validation": .15, "test": .15}
    for key,group in sorted(internal, key=lambda item: (-len(item[1]), item[0])):
        labels = Counter(r["label"] for r in group)
        def priority(split):
            return sum(n * (1 - counts[split][c] / (ratios[split] * totals[c])) for c,n in labels.items())
        split = max(ratios, key=priority)
        counts[split].update(labels)
        for row in group:
            row["split"] = split
    if any(set(counts[s]) != {"real","fake"} for s in ratios):
        raise ValueError("Need independent real and fake components in train, validation and test")
    return dict(schema=1, seed=seed, external=external, rows=rows)


def load(path):
    data = json.loads(path.read_text(encoding="utf8"))
    # Rebuild from original metadata to catch changes to bytes or assignments.
    raw = [{k:v for k,v in r.items() if k not in {"sha256","pixels","dhash","component","split"}}
           for r in data["rows"]]
    if data != prepare(path.parent, raw, data["seed"], data["external"]):
        raise ValueError("Manifest or images changed. Rebuild and revalidate.")
    return data


def save(path, obj):
    with path.open("x", encoding="utf8") as f:
        json.dump(obj, f, indent=2, sort_keys=True, allow_nan=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("records", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--external", action="append", default=[])
    args = parser.parse_args()
    if args.records.resolve().parent != args.manifest.resolve().parent:
        parser.error("Keep manifest beside input records")
    data = prepare(args.records.parent, json.loads(args.records.read_text(encoding="utf8")),
                   args.seed, args.external)
    save(args.manifest, data)
    print(Counter((r["split"], r["dataset"], r["label"]) for r in data["rows"]))
