"""Adapt contrast to illumination. Brightness is not a demographic attribute."""
import cv2
import numpy as np
from PIL import Image


def pil_to_cv2(pil_image: Image.Image) -> np.ndarray:
    """Convert PIL Image (RGB) to OpenCV format (BGR)."""
    return cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)


def cv2_to_pil(cv2_image: np.ndarray) -> Image.Image:
    """Convert OpenCV format (BGR) to PIL Image (RGB)."""
    return Image.fromarray(cv2.cvtColor(cv2_image, cv2.COLOR_BGR2RGB))


def apply_clahe(image: np.ndarray, clip_limit: float = 2.5, grid_size: int = 8) -> np.ndarray:
    """
    Apply CLAHE (Contrast Limited Adaptive Histogram Equalization).

    Standard histogram equalization washes out details, but CLAHE operates on
    local patches, preserving natural appearance while boosting the subtle
    texture gradients that deepfake detectors rely on.

    Args:
        image: BGR image (OpenCV format)
        clip_limit: Contrast limiting threshold (higher = more contrast)
        grid_size: Size of the local patches for adaptive equalization
    """
    # Convert to LAB color space — we only equalize the L (lightness) channel
    # This preserves color information while boosting contrast
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)

    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(grid_size, grid_size))
    l_enhanced = clahe.apply(l_channel)

    lab_enhanced = cv2.merge([l_enhanced, a_channel, b_channel])
    return cv2.cvtColor(lab_enhanced, cv2.COLOR_LAB2BGR)


def apply_white_balance(image: np.ndarray) -> np.ndarray:
    """
    Apply simple white balance correction using the Gray World assumption.

    Normalizes color channels so that the average color of the image is neutral gray.
    Compensates for lighting color casts.
    """
    result = image.copy().astype(np.float32)
    avg_b = np.mean(result[:, :, 0])
    avg_g = np.mean(result[:, :, 1])
    avg_r = np.mean(result[:, :, 2])
    avg_gray = (avg_b + avg_g + avg_r) / 3.0

    if avg_b > 0:
        result[:, :, 0] *= avg_gray / avg_b
    if avg_g > 0:
        result[:, :, 1] *= avg_gray / avg_g
    if avg_r > 0:
        result[:, :, 2] *= avg_gray / avg_r

    return np.clip(result, 0, 255).astype(np.uint8)


def apply_adaptive_sharpening(image: np.ndarray, strength: float = 0.3) -> np.ndarray:
    """
    Light unsharp mask to recover edge details.

    Deepfake artifacts often appear at boundaries (jawline, hairline, around eyes).
    JPEG compression can blur these edges. A gentle sharpen brings
    them back without introducing noise.
    """
    gaussian = cv2.GaussianBlur(image, (0, 0), sigmaX=2.0)
    sharpened = cv2.addWeighted(image, 1.0 + strength, gaussian, -strength, 0)
    return np.clip(sharpened, 0, 255).astype(np.uint8)


def estimate_illumination(image):
    """Mean crop luminance includes shadows and background."""
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    avg_luminance = np.mean(lab[:, :, 0])

    if avg_luminance > 170:
        return "light"
    elif avg_luminance > 120:
        return "medium"
    else:
        return "dark"


def preprocess_face(pil_image: Image.Image, apply_all: bool = True) -> Image.Image:
    cv2_img = pil_to_cv2(pil_image)
    illumination = estimate_illumination(cv2_img)

    # Adaptive CLAHE parameters based on illumination
    clahe_params = {
        "light":  {"clip_limit": 1.5, "grid_size": 8},
        "medium": {"clip_limit": 2.5, "grid_size": 8},
        "dark":   {"clip_limit": 3.5, "grid_size": 6},  # Stronger + finer grid for low light
    }

    params = clahe_params[illumination]
    result = apply_clahe(cv2_img, **params)

    if apply_all:
        result = apply_white_balance(result)

        # Retain the existing sharpening rule for lower luminance crops.
        if illumination in ("medium", "dark"):
            result = apply_adaptive_sharpening(result, strength=0.25)

    return cv2_to_pil(result)


def preprocess_for_detection(pil_image: Image.Image) -> Image.Image:
    """
    Lighter preprocessing applied BEFORE face detection.

    Boosts overall image contrast so the face detector (RetinaFace/MTCNN)
    has a better chance of finding faces under poor lighting.
    """
    cv2_img = pil_to_cv2(pil_image)
    enhanced = apply_clahe(cv2_img, clip_limit=2.0, grid_size=8)
    return cv2_to_pil(enhanced)
