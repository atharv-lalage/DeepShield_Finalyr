from models.image.assets import checkpoint
from models.image.scoring import fake_index, fake_probability
import os
import torch
from transformers import AutoImageProcessor, AutoModelForImageClassification
from PIL import Image

DEVICE = (
    "cuda" if torch.cuda.is_available()
    else "mps" if torch.backends.mps.is_available()
    else "cpu"
)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
FINETUNED_PATH = os.path.join(BASE_DIR, "models", "weights", "finetuned-vit")

# Fallback HuggingFace Hub model
HF_FALLBACK_MODEL = "dima806/deepfake_vs_real_image_detection"

HF_REVISION = "29e4cf9efc543845610045f6ba7e88e5cf9d9301"
vit_processor = None
vit_model = None
_model_source = None  # Track which weights we loaded for logging


def load_vit(candidate=None):
    global vit_processor, vit_model, _model_source

    if candidate is not None and not os.path.isdir(candidate):
        raise FileNotFoundError(candidate)
    local = candidate is not None or os.path.isdir(FINETUNED_PATH)
    source = str(candidate or FINETUNED_PATH) if local else checkpoint(HF_FALLBACK_MODEL, HF_REVISION)
    options = {"local_files_only": True} if local else {"revision": HF_REVISION}
    processor = AutoImageProcessor.from_pretrained(source, **options)
    model = AutoModelForImageClassification.from_pretrained(source, **options).to(DEVICE)
    fake_index(model.config.id2label)
    vit_processor, vit_model = processor, model.eval()
    _model_source = source
    print(f"[vit] Loaded {source}")


def get_fake_prob(image: Image.Image) -> float:
    inputs = vit_processor(images=image, return_tensors="pt").to(DEVICE)
    with torch.no_grad():
        logits = vit_model(**inputs).logits
    return fake_probability(logits, vit_model.config.id2label)


def get_model_info() -> dict:
    """Return info about which weights are loaded (useful for diagnostics)."""
    return {
        "model_source": _model_source,
        "finetuned_path": FINETUNED_PATH,
        "finetuned_exists": os.path.exists(os.path.join(FINETUNED_PATH, "config.json")),
        "hf_fallback": HF_FALLBACK_MODEL,
        "device": str(DEVICE),
    }
