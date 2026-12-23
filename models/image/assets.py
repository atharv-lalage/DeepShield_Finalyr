"""Prefer complete, pinned local research snapshots, then normal library caches."""
from pathlib import Path

PREPARED = Path(__file__).resolve().parents[2] / "data" / "prepared"


def detector_root():
    local = PREPARED / "insightface"
    if (local / "models/buffalo_sc/det_500m.onnx").is_file():
        return local
    return Path.home() / ".insightface"


def checkpoint(repo, revision):
    folder = PREPARED / "hub" / ("models--" + repo.replace("/", "--")) / "snapshots" / revision
    if all((folder / name).is_file() for name in ("config.json", "preprocessor_config.json", "model.safetensors")):
        return str(folder)
    return repo
