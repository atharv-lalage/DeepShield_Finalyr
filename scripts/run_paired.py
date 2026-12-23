"""Run with the isolated CUDA Python from the project root after preparing the manifest."""
import os
from pathlib import Path
import subprocess
import sys


def run(*args):
    subprocess.run([sys.executable, "-B", "-u", *args], check=True)


def main():
    os.environ.update(USE_TF="0", NO_ALBUMENTATIONS_UPDATE="1", HF_HUB_OFFLINE="1",
                      MKL_NUM_THREADS="4", OMP_NUM_THREADS="4", PYTHONIOENCODING="utf-8")
    data = Path("data/raw/paired-v1/manifest.json")
    candidate = Path("data/prepared/paired-head-extended")
    results = Path("data/prepared/paired-results")
    if not data.is_file():
        raise FileNotFoundError("Prepare the paired manifest first")
    run("-c", "import torch; print(torch.__version__,torch.cuda.get_device_name(0)); "
              "x=torch.ones(128,128,device='cuda'); assert (x@x)[0,0].item()==128")
    if not (candidate/"training.json").exists():
        run("-m","scripts.train_head",data,candidate,"--original","--device","cuda","--batch-size","4","--epochs","300")
    for phase, flags in (("validation", []), ("holdout", ["--holdout"])):
        if not (results/f"trained-{phase}.json").exists():
            run("-m","scripts.compare_pilot",data,candidate,results,*flags)
    if not Path("PAIRED_RESULTS.md").exists():
        run("-m","scripts.heldout_report",data,results,"PAIRED_RESULTS.md")


if __name__ == "__main__":
    main()
