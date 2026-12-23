from models.image.assets import checkpoint
from models.image.scoring import fake_index, fake_probability
import torch
from transformers import AutoImageProcessor, AutoModelForImageClassification
from PIL import Image

DEVICE = (
    "cuda" if torch.cuda.is_available()
    else "mps" if torch.backends.mps.is_available()
    else "cpu"
)

SIGLIP_MODEL_ID = "prithivMLmods/deepfake-detector-model-v1"
SIGLIP_REVISION = "c5cb24c6a159dd2b57ca15c6a1065bd0ce8fa380"
siglip_processor = None
siglip_model = None


def load_siglip():
    global siglip_processor, siglip_model
    print("[siglip] Loading SigLIP model...")
    source = checkpoint(SIGLIP_MODEL_ID, SIGLIP_REVISION)
    siglip_processor = AutoImageProcessor.from_pretrained(source, revision=SIGLIP_REVISION)
    siglip_model = AutoModelForImageClassification.from_pretrained(source, revision=SIGLIP_REVISION).to(DEVICE)
    fake_index(siglip_model.config.id2label)
    siglip_model.eval()
    print("[siglip] SigLIP loaded.")


def get_fake_prob(image: Image.Image) -> float:
    inputs = siglip_processor(images=image, return_tensors="pt").to(DEVICE)
    with torch.no_grad():
        logits = siglip_model(**inputs).logits
    return fake_probability(logits, siglip_model.config.id2label)
