"""Recompute scores from saved predictions, checking manifest and frozen choices."""
from collections import Counter, defaultdict
from scripts.frequency_experiment import DATA, OUTPUT, load, digest, fingerprint, json, tune, select, summarize
from scripts.frequency_experiment import coverage_limits
from scripts.eval import metrics, BASELINE


def pct(x):
    return "-" if x is None else f"{100*x:.1f}%"


def verify(data,config,phase):
    result=json.loads((OUTPUT/f"{phase}.json").read_text(encoding="utf8"))
    for key in ("limits","model","weight","sha256","manifest"):
        if result[key]!=config[key]:
            raise ValueError(f"{phase}: mismatched {key}")
    splits={"validation"} if phase=="validation" else {"test","external"}
    expected=[r for r in data["rows"] if r["split"] in splits and
              (phase!="jpeg" or r["dataset"].startswith("OpenFake"))]
    rows=result["predictions"]
    if len(expected)!=len(rows):
        raise ValueError("Missing predictions")
    for row,r in zip(rows,expected):
        if any(row[k]!=v for k,v in r.items()):
            raise ValueError("Row mismatch")
        w=config["weight"]
        if abs(row["fake_score"]-(w*row["multiscale"]+(1-w)*row["spectrum"]))>1e-7:
            raise ValueError("Score mismatch")
    if summarize(rows,config['limits'])!=result['metrics']:
        raise ValueError("Metric mismatch")
    return result


def main():
    data=load(DATA)
    config=json.loads((OUTPUT/"validation.json").read_text(encoding="utf8"))
    if fingerprint(data)!=config["manifest"] or digest((OUTPUT/"heads.safetensors").read_bytes())!=config["sha256"]:
        raise ValueError("Changed inputs or heads")
    verify(data,config,"validation")
    paired=[r for r in config["predictions"] if r["dataset"]=="OpenFake"]
    if config["weight"]!=select(paired) or list(tune(paired))!=config["limits"]:
        raise ValueError("Changed selection")
    counts=Counter(r["split"] for r in data["rows"])
    lines=["# Frequency experiment","",f"Images by partition: {dict(counts)}.",
           f"GPU: {config['device']}. The ViT-B/16 backbone remained frozen. Three linear probes were trained.",
           f"Selected multi-scale weight {config['weight']}, Fourier weight {1-config['weight']}. Low and high cutoffs {config['limits']}.",
           "Fusion and cutoff selection used only matched OpenFake validation pairs. Coverage rules maximize validation accuracy with at least 90% validation coverage. All rows except Selected and coverage rules use the same 0.42 and 0.68 cutoffs.",
           "Accuracy includes abstentions as unsuccessful. Coverage measures definitive answers. A dash means the class was absent.",
           "The external authentic and generated portrait sets are separate single-class checks. Do not combine them into an accuracy estimate.",
           "Ranking counts edits given a higher fake score than their own source. JPEG rows reuse the same pairs after quality-85 compression.",""]
    for phase in ("holdout","jpeg"):
        result=verify(data,config,phase)
        for k in ("original","fake_score"):
            if list(coverage_limits(paired,k))!=result["coverage_rules"][k]:
                raise ValueError("Coverage rule verification failed")
        for dataset,stats in sorted(result["metrics"].items()):
            rows=[r for r in result["predictions"] if r["dataset"]==dataset]
            lines += [f"## {phase} / {dataset} ({len(rows)})","",
                      "| Method | Correct | Coverage | Recall | FPR | Uncertain | Brier | ECE | Edit ranked higher |",
                      "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
            for key,name in [("original","Original ensemble"),("single","Single-scale probe"),
                             ("multiscale","Multi-scale probe"),("spectrum","Spectrum probe"),
                             ("fake_score","Fusion"),("selected","Selected")]:
                m=stats[key]
                rank="-"
                if dataset.startswith("OpenFake"):
                    pairs=defaultdict(dict)
                    for row in rows:
                        pairs[row["source_ids"][0]][row["label"]]=row["fake_score" if key=="selected" else key]
                    wins=sum(x["fake"]>x["real"] for x in pairs.values())
                    rank=f"{wins}/{len(pairs)}"
                lines.append(f"| {name} | {m['tp']+m['tn']} ({pct(m['accuracy_all'])}) | {pct(m['coverage'])} | {pct(m['recall_fake'])} | {pct(m['fpr'])} | {m['uncertain_fake']+m['uncertain_real']} | {m['brier']:.3f} | {m['ece10']:.3f} | {rank} |")
            for key,title in [("original","Original, coverage rule"),("fake_score","Fusion, coverage rule")]:
                bounds=result["coverage_rules"][key]
                m=metrics(rows,bounds,key)
                lines.append(f"| {title} {bounds[0]:.6f} / {bounds[1]:.6f} | {m['tp']+m['tn']} ({pct(m['accuracy_all'])}) | {pct(m['coverage'])} | {pct(m['recall_fake'])} | {pct(m['fpr'])} | {m['uncertain_fake']+m['uncertain_real']} | {m['brier']:.3f} | {m['ece10']:.3f} | - |")
            lines.append("")
            if dataset=="FairFace":
                lines+=["Publisher annotations only. These real photos cannot measure missed fakes by group.","",
                        "| Group | N | Original false alarms | Selected false alarms | Selected uncertain |",
                        "|---|---:|---:|---:|---:|"]
                groups=defaultdict(list)
                for row in rows:
                    if row.get("verified_annotation") is True and row.get("annotation_source"):
                        groups[row["group"]].append(row)
                for g,items in sorted(groups.items()):
                    old=metrics(items,BASELINE,"original")
                    new=metrics(items,config["limits"])
                    lines.append(f"| {g} | {len(items)} | {old['fp']} | {new['fp']} | {new['uncertain_real']} |")
                lines.append("")
    with open("FREQUENCY_RESULTS.md","x",encoding="utf8") as f:
        f.write("\n".join(lines)+"\n")


if __name__=="__main__":
    main()
