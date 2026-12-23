"""Offline CPU or CUDA transfer learning for still images. No production writes."""
import argparse
import copy
import os
from pathlib import Path

os.environ.update(HF_HUB_OFFLINE="1", USE_TF="0", NO_ALBUMENTATIONS_UPDATE="1")
import torch
from torch.nn.functional import cross_entropy
from transformers import AutoImageProcessor, AutoModelForImageClassification

from models.image import ensemble, face_detector, vit_detector
from models.image.assets import checkpoint, detector_root
from models.image.scoring import fake_index
from scripts.finetune import BASE_MODEL, BASE_REVISION, training_samples
from scripts.image_data import fingerprint, load, save


def fit_head(head, train, validation, epochs=20):
    """Choose the minimum validation cross-entropy, including the untouched head."""
    opt = torch.optim.AdamW(head.parameters(), lr=.0005)
    history = []
    best_loss = float("inf")
    for epoch in range(epochs+1):
        if epoch:
            head.train()
            opt.zero_grad()
            loss = cross_entropy(head(train[0]),train[1])
            loss.backward()
            opt.step()
        head.eval()
        with torch.no_grad():
            train_loss = cross_entropy(head(train[0]),train[1]).item()
            val_loss = cross_entropy(head(validation[0]),validation[1]).item()
        history.append(dict(epoch=epoch,train_loss=train_loss,validation_loss=val_loss))
        if val_loss < best_loss:
            best_loss = val_loss
            selected = epoch
            best = copy.deepcopy(head.state_dict())
    head.load_state_dict(best)
    return selected,history


def encode_samples(model, processor, samples, device, batch_size, fake_id):
    """Keep the frozen encoder in evaluation mode. Batch only the face-model tensors."""
    vectors, labels = [], []
    with torch.no_grad():
        for start in range(0,len(samples),batch_size):
            batch = samples[start:start+batch_size]
            crops = []
            for path, label in batch:
                image = ensemble.decode_image(path.read_bytes())
                crop,_ = ensemble.face_input(image)
                crops.append(crop)
                # training_samples encodes fake=0, real=1. The model may use the reverse.
                labels.append(fake_id if label == 0 else 1 - fake_id)
            inputs = processor(images=crops,return_tensors="pt").to(device)
            vectors.append(model.vit(**inputs).last_hidden_state[:,0].clone())
            if start % 64 == 0:
                print(f"Encoded {start+len(batch)} of {len(samples)}",flush=True)
    return torch.cat(vectors),torch.tensor(labels,device=device)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--device",choices=["cpu","cuda"],default="cpu")
    parser.add_argument("--batch-size",type=int,default=1)
    parser.add_argument("--epochs",type=int,default=20)
    parser.add_argument("--original",action="store_true",help="Fine-tune the production fallback head directly")
    args = parser.parse_args()
    if args.device=="cuda" and not torch.cuda.is_available():
        parser.error("CUDA not available. Use the CUDA environment.")
    if args.epochs < 1:
        parser.error("Epoch count must be positive")
    if args.batch_size < 1:
        parser.error("Batch size must be positive")
    device = torch.device(args.device)
    base,revision = ((vit_detector.HF_FALLBACK_MODEL,vit_detector.HF_REVISION)
                     if args.original else (BASE_MODEL,BASE_REVISION))
    if args.output.exists() or args.output.resolve().is_relative_to(Path("models").resolve()):
        parser.error("Choose a new candidate directory outside models")
    torch.manual_seed(42)
    torch.set_num_threads(min(4,torch.get_num_threads()))
    data = load(args.manifest)
    train, validation = training_samples(data,args.manifest.parent)
    source = checkpoint(base,revision)
    options = dict(local_files_only=True,revision=revision)
    model = AutoModelForImageClassification.from_pretrained(source,**options).eval().to(device)
    processor = AutoImageProcessor.from_pretrained(source,**options)
    fake_id = fake_index(model.config.id2label)
    if not (detector_root()/"models/buffalo_sc/det_500m.onnx").exists():
        raise FileNotFoundError("Missing buffalo_sc")
    face_detector.load_face_detector("cpu")
    if not face_detector._USE_RETINAFACE:
        raise RuntimeError("Detector fallback is disabled for research")
    model.vit.requires_grad_(False)

    train_xy = encode_samples(model,processor,train,device,args.batch_size,fake_id)
    val_xy = encode_samples(model,processor,validation,device,args.batch_size,fake_id)
    selected,history = fit_head(model.classifier,train_xy,val_xy,args.epochs)
    print(f"Trained on {len(train)}, validated on {len(validation)}. Selected epoch {selected}")
    print(history[0],history[selected])
    args.output.mkdir(parents=True)
    model.save_pretrained(args.output,safe_serialization=True)
    processor.save_pretrained(args.output)
    save(args.output/"training.json",dict(manifest=fingerprint(data),base=base,
        device=str(device),torch_version=str(torch.__version__),batch_size=args.batch_size,
        gpu=torch.cuda.get_device_name(0) if device.type=="cuda" else None,
        peak_cuda_bytes=torch.cuda.max_memory_allocated() if device.type=="cuda" else None,
        fake_index=fake_id,revision=revision,seed=42,train_count=len(train),validation_count=len(validation),
        method="frozen ViT, linear head, full batch AdamW 0.0005",selected_epoch=selected,history=history))


if __name__ == "__main__":
    main()
