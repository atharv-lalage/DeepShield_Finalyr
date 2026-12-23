"""Offline, paired evaluation. Run from the project root with python -m scripts.eval."""
import argparse
import json
import os
from collections import Counter, defaultdict
from pathlib import Path

from models.image.scoring import combine, fake_index, score, verdict
from scripts.image_data import fingerprint, load, save

BASELINE = (.42, .68)


def ratio(n, d):
    return n / d if d else None


def metrics(rows, limits=BASELINE, field="fake_score"):
    matrix = Counter()
    bins = [[0, 0., 0] for _ in range(10)]
    squared = 0.
    for row in rows:
        p = score(row[field])
        actual = row["label"]
        matrix[actual, verdict(p, *limits)] += 1
        y = int(actual == "fake")
        squared += (p - y)**2
        bucket = bins[min(int(10*p), 9)]
        bucket[0] += 1
        bucket[1] += p
        bucket[2] += y
    n = len(rows)
    tn, fp, ur = (matrix["real",v] for v in ("real","fake","uncertain"))
    tp, fn, uf = (matrix["fake",v] for v in ("fake","real","uncertain"))
    decided = n - ur - uf
    return dict(n=n, tp=tp, fp=fp, tn=tn, fn=fn, uncertain_real=ur, uncertain_fake=uf,
                coverage=ratio(decided,n), uncertain_rate=ratio(ur+uf,n),
                accuracy_all=ratio(tp+tn,n), accuracy_decided=ratio(tp+tn,decided),
                precision_fake=ratio(tp,tp+fp), recall_fake=ratio(tp,tp+fn+uf),
                f1_fake=ratio(2*tp,2*tp+fp+fn+uf),
                fpr=ratio(fp,tn+fp+ur), fnr=ratio(fn,tp+fn+uf),
                brier=ratio(squared,n), ece10=ratio(sum(abs(s-y) for _,s,y in bins),n),
                bins_count_score_sum_positive=bins)


def tune(rows):
    if not rows or any(r["split"] != "validation" for r in rows):
        raise ValueError("Tuning requires validation rows exclusively")
    if {r["label"] for r in rows} != {"fake","real"}:
        raise ValueError("Need both classes for tuning")
    # Fixed review cost. Balance by true class, prefer baseline for ties.
    def loss(limits):
        m = metrics(rows, limits)
        real = m["tn"] + m["fp"] + m["uncertain_real"]
        fake = len(rows) - real
        return ((m["fp"] + .25*m["uncertain_real"])/real +
                (m["fn"] + .25*m["uncertain_fake"])/fake) / 2
    grid = [BASELINE] + [(a,b) for a in (.30,.40,.45,.49) for b in (.51,.60,.70,.80)]
    return min(grid, key=loss)


def report(rows, limits):
    def compare(items):
        result = dict(face_detection_rate=ratio(sum(r.get("face_detected",False) for r in items),len(items)),
                      baseline=metrics(items), candidate=metrics(items, limits),
                    vit=metrics(items, field="vit"), siglip=metrics(items, field="siglip"))
        if all("legacy_index_zero" in item for item in items):
            result["legacy_index_zero"] = metrics(items, field="legacy_index_zero")
        return result
    datasets, groups, kinds = defaultdict(list), defaultdict(list), defaultdict(list)
    for r in rows:
        datasets[r["dataset"]].append(r)
        kinds[r["kind"]].append(r)
        if r.get("verified_annotation") is True and r.get("group") and r.get("annotation_source"):
            groups[r["dataset"],r["annotation_source"],r["group"]].append(r)
    return dict(overall=compare(rows), datasets={k:compare(v) for k,v in datasets.items()},
                kinds={k:compare(v) for k,v in kinds.items()},
                groups=[dict(dataset=d, annotation_source=a, group=g, results=compare(items))
                        for (d,a,g),items in groups.items()])


def evaluate(data, root, predict, model_id, frozen=None):
    """Never pass held-out inputs to a tuning predictor."""
    run = dict(manifest=fingerprint(data), model=model_id)
    if frozen is not None:
        if any(frozen.get(k) != v for k,v in run.items()):
            raise ValueError("Model or manifest differs from validation")
        if frozen.get("phase") != "validation" or tuple(frozen["limits"]) != tune(frozen["predictions"]):
            raise ValueError("Expected frozen validation output")
        validation = [r for r in data["rows"] if r["split"] == "validation"]
        saved = frozen["predictions"]
        if len(validation) != len(saved) or any(
            any(pred.get(key) != value for key,value in row.items())
            for row,pred in zip(validation,saved)
        ):
            raise ValueError("Validation membership mismatch")
        limits = frozen["limits"]
        splits = ("test","external")
    else:
        splits = ("validation",)
    predictions = []
    if isinstance(model_id, dict) and "labels" in model_id:
        vit_index, scene_index = map(fake_index, model_id["labels"])
    else:
        vit_index = scene_index = None
    for row in data["rows"]:
        if row["split"] not in splits:
            continue
        result = predict((root / row["path"]).read_bytes())
        b = result["ensemble_breakdown"]
        p = score(b["final_fake_score"])
        if result["label"] != verdict(p):
            raise ValueError("Inconsistent production decision")
        item = dict(row, fake_score=p, vit=score(b["vit_fake_prob"]),
                    siglip=score(b["siglip_fake_prob"]), face_detected=result["face_detected"])
        if vit_index is not None:
            # Counterfactual for the old index bug only. Same decoded pixels and checkpoints.
            item["legacy_index_zero"] = combine(
                1-item["vit"] if vit_index else item["vit"],
                1-item["siglip"] if scene_index else item["siglip"], item["face_detected"])
        predictions.append(item)
    if frozen is None:
        limits = tune(predictions)
    reports = {}
    for split in splits:
        items = [r for r in predictions if r["split"] == split]
        if items:
            reports[split] = report(items,limits)
    return dict(**run, phase=splits[0], limits=list(limits), predictions=predictions, reports=reports)


def offline_model(candidate=None):
    # Prevent implicit model acquisition, including InsightFace's separate downloader.
    os.environ.update(HF_HUB_OFFLINE="1", NO_ALBUMENTATIONS_UPDATE="1", USE_TF="0")
    from models.image import ensemble, vit_detector, siglip_detector, face_detector
    from scripts.image_data import digest
    from models.image.assets import detector_root
    face_dir = detector_root() / "models/buffalo_sc"
    if not list(face_dir.glob("*.onnx")):
        raise FileNotFoundError(f"Missing local detector: {face_dir}")
    ensemble.load_models(candidate)
    if not face_detector._USE_RETINAFACE:
        raise RuntimeError("Expected buffalo_sc, refusing implicit detector fallback")
    # Identify the actual loaded checkpoint bytes, including local fine-tunes.
    import hashlib
    def weights(model):
        h = hashlib.sha256()
        for name,tensor in model.state_dict().items():
            h.update(name.encode())
            h.update(tensor.detach().cpu().contiguous().numpy().tobytes())
        return h.hexdigest()
    return ensemble.classify_image, dict(
        vit=weights(vit_detector.vit_model), siglip=weights(siglip_detector.siglip_model),
        labels=[vit_detector.vit_model.config.id2label, siglip_detector.siglip_model.config.id2label],
        processors=[vit_detector.vit_processor.to_json_string(),siglip_detector.siglip_processor.to_json_string()],
        detector={p.name:digest(p.read_bytes()) for p in face_dir.glob("*.onnx")},
        evaluation_code=digest(Path(__file__).read_bytes()),
        code={p.name:digest(p.read_bytes()) for p in Path(ensemble.__file__).parent.glob("*.py")})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--candidate", type=Path, help="Local fine-tune from this manifest")
    parser.add_argument("--frozen",type=Path,help="Evaluate test and external using saved validation run")
    args = parser.parse_args()
    data = load(args.manifest)
    frozen = json.loads(args.frozen.read_text(encoding="utf8")) if args.frozen else None
    if args.candidate:
        provenance = json.loads((args.candidate/"training.json").read_text(encoding="utf8"))
        if provenance["manifest"] != fingerprint(data):
            parser.error("Candidate was trained against different splits")
    predict, model = offline_model(args.candidate)
    run = evaluate(data,args.manifest.parent,predict,json.loads(json.dumps(model)),frozen)
    save(args.output,run)
    print(run["phase"],run["limits"],len(run["predictions"]))


if __name__ == "__main__":
    main()
