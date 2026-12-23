"""Offline training, validation selection and independent holdout phases."""
import argparse
import io
import json
import os
from pathlib import Path

os.environ.update(HF_HUB_OFFLINE="1", USE_TF="0", NO_ALBUMENTATIONS_UPDATE="1")
import torch
from safetensors.torch import load_file, save_file

from models.image import ensemble, vit_detector
from models.image.frequency import FrequencyHead, multiscale, spectrum, fit
from models.image.scoring import verdict
from scripts.image_data import digest, fingerprint, load, save
from scripts.eval import metrics, offline_model, tune, BASELINE

BRANCHES=("single","multiscale","spectrum")
OUTPUT=Path("data/prepared/frequency-v1")
DATA=Path("data/raw/frequency-v1/manifest.json")


@torch.no_grad()
def encode(images,device):
    pixels=vit_detector.vit_processor(images=images,return_tensors="pt").pixel_values.to(device)
    first,fused=multiscale(vit_detector.vit_model.vit,pixels)
    return {"single":first, "multiscale":fused, "spectrum":spectrum(pixels)}


def extract(rows,device,predict=None,jpeg=False):
    blobs={name:[] for name in BRANCHES}
    labels=[]
    results=[]
    for i in range(0,len(rows),4):
        images=[]
        for row in rows[i:i+4]:
            raw=(DATA.parent/row["path"]).read_bytes()
            if digest(raw)!=row["sha256"]:
                raise ValueError("Image changed")
            if jpeg:
                buffer=io.BytesIO()
                ensemble.decode_image(raw).save(buffer,format="JPEG",quality=85)
                raw=buffer.getvalue()
            images.append(ensemble.decode_image(raw))
            if predict:
                res=predict(raw)
                results.append(dict(row,original=res["ensemble_breakdown"]["final_fake_score"],
                                    face_detected=res["face_detected"]))
            labels.append(float(row["label"]=="fake"))
        for name,part in encode(images,device).items():
            blobs[name].append(part)
        if i%100==0:
            print("Extracting",i,"of",len(rows),flush=True)
    return {k:torch.cat(v) for k,v in blobs.items()},torch.tensor(labels,device=device),results


def select(rows):
    if not rows or any(r["split"]!="validation" for r in rows):
        raise ValueError("Validation only")
    # Minimize probability error on matched validation sources only.
    def cost(alpha):
        return sum((alpha*r["multiscale"]+(1-alpha)*r["spectrum"]-
                    int(r["label"]=="fake"))**2 for r in rows)/len(rows)
    return min([.5,.25,.75,0.,1.],key=cost)


@torch.no_grad()
def scores(rows,features,models):
    for name,model in models.items():
        probs=model(features[name]).sigmoid().tolist()
        for row,prob in zip(rows,probs):
            row[name]=prob


def fuse(rows,alpha):
    for row in rows:
        row["fake_score"]=alpha*row["multiscale"]+(1-alpha)*row["spectrum"]


def summarize(rows,limits):
    groups={}
    for dataset in sorted({r["dataset"] for r in rows}):
        subset=[r for r in rows if r["dataset"]==dataset]
        groups[dataset]={name:metrics(subset,BASELINE,name)
                         for name in ("original",*BRANCHES,"fake_score")}
        groups[dataset]["selected"]=metrics(subset,limits)
    return groups


def train(data,device,predict,identity):
    parts={k:[r for r in data["rows"] if r["split"]==k] for k in ("train","validation")}
    x,y,_=extract(parts["train"],device)
    vx,vy,rows=extract(parts["validation"],device,predict)
    nets,history={},{}
    for name in BRANCHES:
        nets[name],history[name]=fit((x[name],y),(vx[name],vy))
    scores(rows,vx,nets)
    paired=[r for r in rows if r["dataset"]=="OpenFake"]
    alpha=select(paired)
    fuse(rows,alpha)
    limits=tune(paired)
    OUTPUT.mkdir(parents=True,exist_ok=False)
    checkpoint=OUTPUT/"heads.safetensors"
    save_file({name+"."+key:value.cpu() for name,net in nets.items()
               for key,value in net.state_dict().items()},str(checkpoint))
    config=dict(manifest=fingerprint(data),model=identity,history=history,weight=alpha,limits=list(limits),
                sha256=digest(checkpoint.read_bytes()),training_count=len(y),validation_count=len(vy),
                device=torch.cuda.get_device_name(),peak_bytes=torch.cuda.max_memory_allocated(),
                version=str(torch.__version__),metrics=summarize(rows,limits),predictions=rows)
    save(OUTPUT/"validation.json",config)
    print(history,alpha,limits)


def restore(identity,device):
    config=json.loads((OUTPUT/"validation.json").read_text(encoding="utf8"))
    checkpoint=OUTPUT/"heads.safetensors"
    if identity!=config["model"] or config["sha256"]!=digest(checkpoint.read_bytes()):
        raise ValueError("Model changed")
    state=load_file(str(checkpoint))
    heads={}
    for name in BRANCHES:
        model=FrequencyHead(len(state[name+".mean"]))
        model.load_state_dict({k.split(".",1)[1]:v for k,v in state.items() if k.startswith(name+".")})
        heads[name]=model.eval().to(device)
    return heads,config


def coverage_limits(rows,field):
    """Maximize correct decisions on balanced source pairs with >=90% coverage."""
    if not rows or any(r["split"]!="validation" for r in rows):
        raise ValueError("Validation only")
    candidates=[]
    for i in range(10,91):
        for margin in (0.000001,.01,.025,.05,.075):
            limits=(i/100-margin,i/100+margin)
            m=metrics(rows,limits,field)
            if m["coverage"]>=.90:
                candidates.append((m["accuracy_all"],m["coverage"],-abs(i-50),limits))
    return max(candidates)[-1]


def freeze():
    config=json.loads((OUTPUT/"validation.json").read_text())
    rows=[r for r in config["predictions"] if r["dataset"]=="OpenFake"]
    rules={k:coverage_limits(rows,k) for k in ("original","fake_score")}
    save(OUTPUT/"coverage.json",rules)
    print(rules)


def holdout(data,device,predict,identity,jpeg=False):
    nets,config=restore(identity,device)
    if config["manifest"]!=fingerprint(data):
        raise ValueError("Changed manifest")
    paired=[r for r in config["predictions"] if r["dataset"]=="OpenFake"]
    if config["weight"]!=select(paired) or config["limits"]!=list(tune(paired)):
        raise ValueError("Invalid validation selection")
    rules=json.loads((OUTPUT/"coverage.json").read_text())
    if any(list(coverage_limits(paired,k))!=rules[k] for k in ("original","fake_score")):
        raise ValueError("Coverage thresholds changed")
    subset=[r for r in data["rows"] if r["split"] in ("test","external")]
    if jpeg:
        subset=[r for r in subset if r["dataset"].startswith("OpenFake")]
    x,_,rows=extract(subset,device,predict,jpeg=jpeg)
    scores(rows,x,nets)
    fuse(rows,config["weight"])
    save(OUTPUT/("jpeg.json" if jpeg else "holdout.json"),dict(jpeg_quality=85 if jpeg else None,manifest=config["manifest"],model=identity,
         limits=config["limits"],weight=config["weight"],sha256=config["sha256"],coverage_rules=rules,
         metrics=summarize(rows,config["limits"]),predictions=rows))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=["train","holdout","jpeg","predict"])
    parser.add_argument("--image",type=Path)
    args=parser.parse_args()
    if args.phase=="train" and OUTPUT.exists():
        parser.error("Use a fresh output directory")
    if args.phase in ("holdout","jpeg") and (OUTPUT/(args.phase+".json")).exists():
        parser.error("Holdout already scored")
    torch.manual_seed(42)
    torch.set_num_threads(4)
    device=torch.device("cuda")
    if not torch.cuda.is_available():
        raise RuntimeError("Use the project's CUDA environment")
    predict,identity=offline_model()
    identity=json.loads(json.dumps(identity))
    if args.phase=="predict":
        if not args.image:
            parser.error("Supply --image")
        nets,config=restore(identity,device)
        raw=args.image.read_bytes()
        rows=[dict(original=predict(raw)["ensemble_breakdown"]["final_fake_score"])]
        scores(rows,encode([ensemble.decode_image(raw)],device),nets)
        fuse(rows,config["weight"])
        rule=json.loads((OUTPUT/"coverage.json").read_text())["fake_score"]
        print(dict(rows[0],experimental_label=verdict(rows[0]["fake_score"],*config["limits"]),
                   coverage_label=verdict(rows[0]["fake_score"],*rule)))
        return
    data=load(DATA)
    if args.phase=="train":
        train(data,device,predict,identity)
        freeze()
    else:
        holdout(data,device,predict,identity,jpeg=args.phase=="jpeg")


if __name__=="__main__":
    main()
