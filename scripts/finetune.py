"""Train an offline candidate on verified manifest partitions."""
import argparse
import os
os.environ.update(HF_HUB_OFFLINE="1", USE_TF="0")
import sys
from pathlib import Path
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.image_data import load, fingerprint, save
from models.image.scoring import fake_index
from models.image.assets import checkpoint
from PIL import ImageOps
import random

import torch
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter
from torch.nn import CrossEntropyLoss
from torch.utils.data import Dataset
from transformers import (
    AutoImageProcessor,
    AutoModelForImageClassification,
    Trainer,
    TrainingArguments,
)

BASE_MODEL      = "prithivMLmods/Deepfake-Detection-Exp-02-21"
BASE_REVISION = "adf169cf452ea42f80d8cdca1302c8c9d09d1725"
EPOCHS             = 5           # Increased from 3 → 5 for better convergence
BATCH_SIZE         = 8           # Reduced for 4GB VRAM
GRAD_ACCUM_STEPS   = 4           # Effective batch size = 8 × 4 = 32
LEARNING_RATE      = 1.5e-5      # Slightly lower for more stable finetuning
REAL_CLASS_WEIGHT  = 3.0         # Increased from 2.5 → 3.0 to reduce false positives
SEED               = 42

random.seed(SEED)
torch.manual_seed(SEED)
np.random.seed(SEED)

# Label mapping — must match config.json: {0: Deepfake, 1: Real}
LABEL2ID = {"Deepfake": 0, "Real": 1}
ID2LABEL = {0: "Deepfake", 1: "Real"}

def augment_image(image):
    """Vary illumination, contrast, orientation and blur."""
    # Random brightness shift (0.7 → 1.3) — simulates different lighting
    if random.random() < 0.5:
        factor = random.uniform(0.7, 1.3)
        image = ImageEnhance.Brightness(image).enhance(factor)

    # Random contrast shift (0.8 → 1.2) — simulates different contrast
    if random.random() < 0.5:
        factor = random.uniform(0.8, 1.2)
        image = ImageEnhance.Contrast(image).enhance(factor)

    # Random saturation shift (0.7 → 1.3) — simulates different saturation
    if random.random() < 0.4:
        factor = random.uniform(0.7, 1.3)
        image = ImageEnhance.Color(image).enhance(factor)

    # Random horizontal flip
    if random.random() < 0.5:
        image = image.transpose(Image.FLIP_LEFT_RIGHT)

    # Slight blur (simulates phone camera / WhatsApp compression)
    if random.random() < 0.15:
        image = image.filter(ImageFilter.GaussianBlur(radius=0.5))

    return image


# ─────────────────────────────────────────────────────────────────────────────
# Dataset
# ─────────────────────────────────────────────────────────────────────────────
class DeepfakeDataset(Dataset):
    def __init__(self, samples: list[tuple[Path, int]], processor, augment: bool = False):
        self.samples   = samples
        self.processor = processor
        self.augment   = augment

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        with Image.open(path) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")

        # Apply augmentation during training
        if self.augment:
            image = augment_image(image)

        pixel_values = self.processor(
            images=image, return_tensors="pt"
        )["pixel_values"].squeeze(0)
        return {"pixel_values": pixel_values, "labels": torch.tensor(label)}


# ─────────────────────────────────────────────────────────────────────────────
# Weighted Trainer
# ─────────────────────────────────────────────────────────────────────────────
class WeightedTrainer(Trainer):
    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels  = inputs.pop("labels")
        outputs = model(**inputs)
        logits  = outputs.logits
        weights = torch.ones(len(LABEL2ID), device=logits.device)
        weights[LABEL2ID["Real"]] = REAL_CLASS_WEIGHT
        loss = CrossEntropyLoss(weight=weights)(logits, labels)
        return (loss, outputs) if return_outputs else loss


# ─────────────────────────────────────────────────────────────────────────────
# Metrics
# ─────────────────────────────────────────────────────────────────────────────
def compute_metrics(eval_pred):
    """Compute accuracy, precision, recall for validation logging."""
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)

    accuracy = np.mean(preds == labels)

    # Per-class metrics (0 = Deepfake, 1 = Real)
    tp_fake = np.sum((preds == 0) & (labels == 0))
    fp_fake = np.sum((preds == 0) & (labels == 1))  # Real misclassified as Fake
    fn_fake = np.sum((preds == 1) & (labels == 0))

    precision_fake = tp_fake / (tp_fake + fp_fake) if (tp_fake + fp_fake) > 0 else 0
    recall_fake    = tp_fake / (tp_fake + fn_fake) if (tp_fake + fn_fake) > 0 else 0

    # False positive rate for Real images (this is what we want to minimize)
    total_real = np.sum(labels == 1)
    false_positive_rate = fp_fake / total_real if total_real > 0 else 0

    return {
        "accuracy":            accuracy,
        "precision_fake":      precision_fake,
        "recall_fake":         recall_fake,
        "false_positive_rate": false_positive_rate,  # Real images wrongly called fake
    }


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────
def training_samples(data, root):
    def samples(split):
        return [(root/r["path"], int(r["label"] == "real"))
                for r in data["rows"] if r["split"] == split]
    return samples("train"), samples("validation")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    data = load(args.manifest)
    train_data, val_data = training_samples(data, args.manifest.parent)
    OUTPUT_DIR = args.output
    deployed = Path(__file__).resolve().parents[1]/"models/weights/finetuned-vit"
    if OUTPUT_DIR.resolve().is_relative_to(deployed.resolve()):
        parser.error("Choose a candidate directory outside the deployed model")
    if OUTPUT_DIR.exists():
        parser.error("Use a fresh candidate directory")
    source = checkpoint(BASE_MODEL, BASE_REVISION)
    processor = AutoImageProcessor.from_pretrained(source, revision=BASE_REVISION, local_files_only=True)
    model = AutoModelForImageClassification.from_pretrained(source, revision=BASE_REVISION, local_files_only=True)
    if fake_index(model.config.id2label) != 0:
        raise ValueError("Training base must use fake=0, real=1")
    model.config.id2label = ID2LABEL
    model.config.label2id = LABEL2ID

    # 4. Datasets (with augmentation for training)
    train_ds = DeepfakeDataset(train_data, processor, augment=True)
    val_ds   = DeepfakeDataset(val_data,   processor, augment=False)

    # 5. Training args (optimized for RTX 3050 4GB)
    OUTPUT_DIR.mkdir(parents=True)
    save(OUTPUT_DIR / "training.json", dict(manifest=fingerprint(data), seed=SEED,
         base=BASE_MODEL, revision=BASE_REVISION))
    use_cuda = torch.cuda.is_available()

    print(f"\n[train] Device: {'CUDA (' + torch.cuda.get_device_name(0) + ')' if use_cuda else 'CPU'}")
    print(f"[train] Batch size: {BATCH_SIZE} × {GRAD_ACCUM_STEPS} accumulation = {BATCH_SIZE * GRAD_ACCUM_STEPS} effective")
    print(f"[train] Epochs: {EPOCHS}")
    print(f"[train] Learning rate: {LEARNING_RATE}")
    print(f"[train] Real class weight: {REAL_CLASS_WEIGHT}")
    print(f"[train] FP16: {use_cuda}")

    args = TrainingArguments(
        output_dir                  = str(OUTPUT_DIR),
        num_train_epochs            = EPOCHS,
        per_device_train_batch_size = BATCH_SIZE,
        per_device_eval_batch_size  = BATCH_SIZE,
        gradient_accumulation_steps = GRAD_ACCUM_STEPS,
        learning_rate               = LEARNING_RATE,
        warmup_ratio                = 0.1,
        weight_decay                = 0.01,
        eval_strategy               = "epoch",
        save_strategy               = "epoch",
        load_best_model_at_end      = True,
        metric_for_best_model       = "eval_loss",
        greater_is_better           = False,
        logging_steps               = 25,
        dataloader_num_workers      = 2,
        fp16                        = use_cuda,  # Mixed precision on GPU

        # Memory optimization for 4GB VRAM
        dataloader_pin_memory       = use_cuda,
        optim                       = "adamw_torch",

        report_to                   = "none",
        save_total_limit            = 2,
        seed                        = SEED,
    )

    # 6. Train
    print(f"\n[train] Starting — {EPOCHS} epochs over {len(train_data)} samples")
    if use_cuda:
        print(f"[train] Estimated time: 15-25 min on RTX 3050")
    else:
        print(f"[train] Estimated time: 90-180 min on CPU")
    print()

    trainer = WeightedTrainer(
        model           = model,
        args            = args,
        train_dataset   = train_ds,
        eval_dataset    = val_ds,
        compute_metrics = compute_metrics,
    )
    trainer.train()

    # 7. Final evaluation
    print("\n[eval] Running final evaluation...")
    metrics = trainer.evaluate()
    print(f"\n[eval] Results:")
    print(f"  Accuracy:            {metrics.get('eval_accuracy', 0):.4f}")
    print(f"  Fake Precision:      {metrics.get('eval_precision_fake', 0):.4f}")
    print(f"  Fake Recall:         {metrics.get('eval_recall_fake', 0):.4f}")
    print(f"  False Positive Rate: {metrics.get('eval_false_positive_rate', 0):.4f}")
    print(f"    (↑ lower is better — this measures how often REAL faces are wrongly called fake)")

    # 8. Save
    print(f"\n[save] Saving finetuned model to {OUTPUT_DIR} ...")
    trainer.save_model(str(OUTPUT_DIR))
    processor.save_pretrained(str(OUTPUT_DIR))
    print("Candidate saved. Evaluate independently before deployment.")


if __name__ == "__main__":
    main()
