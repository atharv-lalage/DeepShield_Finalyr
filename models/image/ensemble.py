"""Image classifier. Preserve the production fusion policy until independently tested."""
from PIL import Image, ImageOps
from models.image.scoring import combine, verdict
import io
import torch

from models.image.face_detector import load_face_detector, detect_and_crop_face
from models.image.preprocessing import preprocess_face, preprocess_for_detection
from models.image.vit_detector import get_fake_prob as vit_fake_prob, load_vit
from models.image.siglip_detector import get_fake_prob as siglip_fake_prob, load_siglip

# ── Ensemble weights ──────────────────────────────────────────────────────────
DEVICE = (
    "cuda" if torch.cuda.is_available()
    else "mps" if torch.backends.mps.is_available()
    else "cpu"
)


def load_models(candidate=None):
    """Load all models: face detector + ViT + SigLIP."""
    print("[ensemble] Loading face detector...")
    load_face_detector(device=DEVICE)
    print("[ensemble] Face detector ready.")
    load_vit(candidate)
    load_siglip()


def detect_face(pil_image: Image.Image) -> tuple[Image.Image, bool]:
    """
    Detect and crop the primary face with two-pass strategy:
      Pass 1: Try detection on original image
      Pass 2: If no face found, apply CLAHE preprocessing and retry

    Returns:
        tuple: (face_crop_PIL, face_was_detected)
    """
    # Pass 1: Try on original image
    face_crop, found = detect_and_crop_face(pil_image)
    if found:
        return face_crop, True

    # Retry after enhancing contrast.
    print("[ensemble] Pass 1 failed — retrying with CLAHE-enhanced image...")
    enhanced = preprocess_for_detection(pil_image)
    face_crop, found = detect_and_crop_face(enhanced)
    if found:
        return face_crop, True

    # Fallback: no face detected at all
    print("[ensemble] No face detected after 2 passes — using full image as fallback.")
    return pil_image, False


def classify_image(image_bytes: bytes) -> dict:
    """
    Full ensemble classification pipeline:
      1. Open image
      2. Detect + crop face (RetinaFace with CLAHE fallback)
      3. Preprocess face crop (illumination-aware CLAHE)
      4. ViT analyzes the preprocessed face crop
      5. SigLIP analyzes the full original image
      6. Smart ensemble merges predictions with fixed thresholds
    """
    original_image = decode_image(image_bytes)
    focused_image, face_detected = face_input(original_image)
    vit_fake = vit_fake_prob(focused_image)
    siglip_fake = siglip_fake_prob(original_image)
    final_fake_score = combine(vit_fake, siglip_fake, face_detected)
    final_real_score = 1 - final_fake_score
    label = verdict(final_fake_score)
    # Keep the legacy numeric field for clients. It measures binary support,
    # never the probability that an uncertain decision is correct.
    confidence = max(final_fake_score, final_real_score)

    return {
        "media_type": "image",
        "label":      label,
        "confidence": round(confidence, 4),
        "score_type": "uncalibrated",
        "face_detected": face_detected,
        "ensemble_breakdown": {
            "vit_fake_prob":    vit_fake,
            "siglip_fake_prob": siglip_fake,
            "final_fake_score": final_fake_score,
            "final_real_score": final_real_score,
        },
    }


class InvalidImage(ValueError):
    pass


def decode_image(data):
    try:
        with Image.open(io.BytesIO(data)) as image:
            if image.format not in {"JPEG", "WEBP", "GIF", "PNG"} or image.width * image.height > 40000000:
                raise InvalidImage("Unsupported image format or dimensions")
            return ImageOps.exif_transpose(image).convert("RGB")
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as exc:
        raise InvalidImage("Invalid, unsupported or oversized image") from exc


def face_input(image):
    crop, detected = detect_face(image)
    return (preprocess_face(crop) if detected else crop), detected
