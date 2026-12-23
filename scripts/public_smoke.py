"""Verify or restore six public smoke inputs. Never use as a benchmark."""
import argparse
import json
import struct
import urllib.request
import zlib
from pathlib import Path

from scripts.image_data import digest, prepare, save

SOURCE = Path(__file__).with_name("smoke_sources.json")


def generated_prefix():
    # Read just the first three PNGs, never the full archive.
    url = ("https://huggingface.co/datasets/poloclub/diffusiondb/resolve/"
           "fb620fbe49fa4420e0734bd9c0df11f51176b61f/images/part-000001.zip")
    request = urllib.request.Request(url, headers={"Range": "bytes=0-4194303"})
    with urllib.request.urlopen(request, timeout=25) as response:
        if response.status != 206:
            raise ValueError("Server did not honor byte range")
        raw = response.read(4194304)
    images = {}
    for _ in range(3):
        magic, _, flags, method, _, _, crc, size, length, n, e = struct.unpack_from("<4s5H3I2H", raw)
        if magic != b"PK\x03\x04" or flags or method != 8 or length > 3000000:
            raise ValueError("Unexpected archive header")
        start = 30+n+e
        data = zlib.decompressobj(-15).decompress(raw[start:start+size], 3000001)
        if len(data) != length or zlib.crc32(data) != crc:
            raise ValueError("Invalid sample bytes")
        images[raw[30:30+n].decode("ascii")] = data
        raw = raw[start+size:]
    return images


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--restore", action="store_true", help="Fetch pinned public samples in a fresh directory")
    args = parser.parse_args()
    rows = json.loads(SOURCE.read_text(encoding="utf8"))
    if args.restore:
        import skimage
        if skimage.__version__ != "0.25.2":
            parser.error("Restore requires the recorded scikit-image 0.25.2")
        args.root.mkdir(parents=True)
        generated = generated_prefix()
        for row in rows:
            if row["dataset"] == "DiffusionDB":
                raw = generated[row["source"].split("#")[1]]
            else:
                raw = (Path(skimage.__file__).parent/"data"/row["path"]).read_bytes()
            if digest(raw) != row["expected_sha256"]:
                raise ValueError("Unexpected public image checksum")
            with (args.root/row["path"]).open("xb") as f:
                f.write(raw)
        save(args.root/"records.json", rows)
    data = prepare(args.root,rows)
    if args.restore:
        save(args.root/"manifest.json",data)
    for r in data["rows"]:
        print(r["path"], r["label"], r["split"], "checksum verified")


if __name__ == "__main__":
    main()
