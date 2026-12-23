"""Paired comparison. Run validation first, then a separate frozen holdout pass."""
import argparse
import json
import os
from pathlib import Path

os.environ.update(HF_HUB_OFFLINE="1", USE_TF="0", NO_ALBUMENTATIONS_UPDATE="1")
import torch

from models.image.assets import checkpoint
from models.image.vit_detector import HF_FALLBACK_MODEL, HF_REVISION, FINETUNED_PATH
from scripts.eval import evaluate, offline_model
from scripts.finetune import BASE_MODEL, BASE_REVISION
from scripts.image_data import fingerprint, load, save


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest",type=Path)
    parser.add_argument("candidate",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--holdout",action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(min(torch.get_num_threads(),4))
    data = load(args.manifest)
    trained = json.loads((args.candidate/"training.json").read_text())
    if trained["manifest"] != fingerprint(data):
        raise ValueError("Candidate trained on different partitions")
    models = {"default":None,"base":Path(checkpoint(BASE_MODEL,BASE_REVISION)),"trained":args.candidate}
    if trained["base"] == HF_FALLBACK_MODEL:
        if trained["revision"] != HF_REVISION or Path(FINETUNED_PATH).exists():
            raise ValueError("Expected pinned unmodified fallback for paired comparison")
        models = {"default":None,"trained":args.candidate}
    phase = "holdout" if args.holdout else "validation"
    args.output.mkdir(parents=True,exist_ok=True)
    for name in models:
        if (args.output/f"{name}-{phase}.json").exists():
            raise FileExistsError("Use a fresh result directory")
        if args.holdout and not (args.output/f"{name}-validation.json").is_file():
            raise FileNotFoundError("Validate all models before opening the holdout")

    for name,model in models.items():
        frozen = None
        if args.holdout:
            frozen = json.loads((args.output/f"{name}-validation.json").read_text(encoding="utf8"))
        predict,identity = offline_model(model)
        identity = json.loads(json.dumps(identity))
        run = evaluate(data,args.manifest.parent,predict,identity,frozen)
        save(args.output/f"{name}-{phase}.json",run)
        print(name,phase,run["limits"],len(run["predictions"]),flush=True)


if __name__ == "__main__":
    main()
