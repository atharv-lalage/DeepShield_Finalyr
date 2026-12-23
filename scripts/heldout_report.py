"""Verify saved, paired predictions and summarize held-out results without refitting."""
import argparse
import json
from pathlib import Path

from scripts.image_data import fingerprint, load
from scripts.eval import report, tune


def check(data, val, held):
    if val["phase"] != "validation" or held["phase"] != "test":
        raise ValueError("Expected validation and held-out reports")
    if val["manifest"] != fingerprint(data) or held["manifest"] != val["manifest"]:
        raise ValueError("Manifest changed")
    if val["model"] != held["model"] or held["limits"] != val["limits"]:
        raise ValueError("Checkpoint or decisions changed")
    if tuple(val["limits"]) != tune(val["predictions"]):
        raise ValueError("Cutoffs do not reproduce from validation")
    for result,splits in [(val,("validation",)),(held,("test","external"))]:
        expected = [row for row in data["rows"] if row["split"] in splits]
        if len(result["predictions"]) != len(expected):
            raise ValueError("Incomplete predictions")
        for row,pred in zip(expected,result["predictions"]):
            if any(pred.get(k) != v for k,v in row.items()):
                raise ValueError("Predictions do not match source records")
        for split in splits:
            subset = [x for x in result["predictions"] if x["split"]==split]
            if subset and report(subset,result["limits"]) != result["reports"][split]:
                raise ValueError("Metric verification failed")


def summary(manifest, folder):
    data = load(manifest)
    runs = {}
    for f in sorted(folder.glob("*-validation.json")):
        model = f.name.removesuffix("-validation.json")
        val = json.loads(f.read_text(encoding="utf8"))
        held = json.loads((folder/f"{model}-holdout.json").read_text(encoding="utf8"))
        check(data,val,held)
        runs[model] = held
    if not {"default","trained"}.issubset(runs):
        raise ValueError("Missing original or trained results")
    comparison = ("default","base","trained") if "base" in runs else ("default","trained")
    names = {"default":"Original", "base":"Training base", "trained":"Trained"}
    lines = ["# Held-out image comparison","",
             "All runs passed source, split, checkpoint, threshold and metric verification.",
             "Each pair uses the same photos. Scores describe this sample only.","",
             "Accuracy includes uncertain outcomes in the denominator. Coverage is the share with a decision.",
             "Recall counts uncertain fakes as missed. FPR counts real photos called fake.",
             "A dash means the class is absent. Brier and ECE use unthresholded fake scores. Lower is better.",""]
    def pct(x):
        return "-" if x is None else f"{100*x:.1f}%"
    for policy,title in [("baseline","Shared production cutoffs"),("candidate","Validation-selected cutoffs")]:
        lines += ["## "+title,"",
            "| Split and dataset | Model | N | Correct | Coverage | Fake recall | FPR | Unsure | Brier | ECE | Faces found |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for split, block in runs["default"]["reports"].items():
            for ds in block["datasets"]:
                for name in comparison:
                    g=runs[name]["reports"][split]["datasets"][ds]
                    x=g[policy]
                    lines.append(f"| {split} / {ds} | {names[name]} | {x['n']} | {x['tp']+x['tn']} ({pct(x['accuracy_all'])}) | {pct(x['coverage'])} | {pct(x['recall_fake'])} | {pct(x['fpr'])} | {x['uncertain_fake']+x['uncertain_real']} | {x['brier']:.3f} | {x['ece10']:.3f} | {pct(g['face_detection_rate'])} |")
        lines.append("")
    if any(r["dataset"]=="OpenFake" for r in runs["default"]["predictions"]):
        from collections import defaultdict
        lines += ["## Matched source checks", "",
                  "Each edit should receive a higher fake score than its own original. Equal scores do not count as wins. Same verdict uses the shared production cutoffs, including uncertainty.", "",
                  "| Dataset | Model | Edit scored higher | Same verdict |",
                  "|---|---|---:|---:|"]
        from models.image.scoring import verdict
        for dataset in ("OpenFake","OpenFake-LongCat"):
            for name in comparison:
                pairs = defaultdict(dict)
                for row in runs[name]["predictions"]:
                    if row["dataset"] == dataset:
                        pairs[row["source_ids"][0]][row["label"]] = row["fake_score"]
                if not pairs:
                    continue
                wins = sum(p["fake"] > p["real"] for p in pairs.values())
                same = sum(verdict(p["fake"]) == verdict(p["real"]) for p in pairs.values())
                lines.append(f"| {dataset} | {names[name]} | {wins}/{len(pairs)} | {same}/{len(pairs)} |")
        lines.append("")
    lines += ["## Frozen decision rules","", "Production calls scores at or below 0.42 real and at or above 0.68 fake.",
              "The validation-selected alternatives use these low and high cutoffs.", ""]
    for name in comparison:
        lo,hi = runs[name]["limits"]
        lines.append(f"- {names[name]} uses {lo} and {hi}.")
    lines += ["", "The original and trained systems share a scene classifier. No candidate was deployed.",
              "Treat single-class datasets as stress checks. Their accuracy cannot measure two-class performance.",
              "A face found somewhere in a scene does not imply the manipulated face was selected."]
    return "\n".join(lines)+"\n"


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest",type=Path)
    parser.add_argument("folder",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    text=summary(args.manifest,args.folder)
    with args.output.open("x",encoding="utf8") as f:
        f.write(text)
