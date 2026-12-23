"""Create paired, controlled retouching fixtures from licensed adult photographs."""
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

from scripts.image_data import digest, prepare, save

ROOT = Path("data/raw/portrait-pilot")


def local_warp(rgb, seed):
    """Smooth, deterministic local geometric distortion without identity substitution."""
    h,w = rgb.shape[:2]
    y,x = np.indices((h,w), dtype=np.float32)
    cx,cy = (.45 if seed % 2 else .55)*w, .55*h
    radius = min(w,h)*.28
    falloff = np.maximum(0, 1 - ((x-cx)**2+(y-cy)**2)/radius**2)**2
    scale = 1 + (.48 if seed % 3 else -.4)*falloff
    return cv2.remap(rgb, cx+(x-cx)*scale, cy+(y-cy)*scale, cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_REFLECT_101)


def pairs(root, photo):
    path = root/photo["path"]
    if digest(path.read_bytes()) != photo["expected_sha256"]:
        raise ValueError("Photograph checksum changed")
    with Image.open(path) as im:
        rgb = np.asarray(ImageOps.exif_transpose(im).convert("RGB"))
    edited = local_warp(rgb, int(photo["expected_sha256"][:8],16))
    if np.array_equal(rgb,edited):
        raise ValueError("Expected a distinct controlled edit")
    for name, pixels in (("original",rgb),("warp",edited)):
        # Both arms have identical decode and encoding histories.
        target = root / f"{path.stem}-{name}.png"
        with target.open("xb") as output:
            Image.fromarray(pixels).save(output,format="PNG")
        row = dict(photo,path=target.name,expected_sha256=digest(target.read_bytes()),
                   parent_sha256=photo["expected_sha256"])
        if name == "warp":
            row.update(label="fake",kind="controlled geometric retouch",
                       label_source="local_warp v1, derived from cited photograph")
        yield row


def main():
    photos = json.loads((ROOT/"photos.json").read_text())
    rows = [item for photo in photos for item in pairs(ROOT,photo)]
    external = ["FairFace-validation"]
    if (ROOT/"open.json").exists():
        scenes = json.loads((ROOT/"open.json").read_text())
        if scenes:
            rows.extend(scenes)
            external.append("OpenForensics")
    manifest = prepare(ROOT,rows,seed=42,external=external)
    save(ROOT/"records.json",rows)
    save(ROOT/"manifest.json",manifest)
    from collections import Counter
    print(Counter((r["split"],r["dataset"],r["label"]) for r in manifest["rows"]))


if __name__ == "__main__":
    main()
