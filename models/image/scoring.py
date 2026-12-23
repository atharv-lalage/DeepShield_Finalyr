"""Binary model contract. Scores are not calibrated probabilities of correctness."""
from math import isfinite


def fake_index(mapping):
    if not isinstance(mapping, dict) or len(mapping) != 2:
        raise ValueError(f"Expected two named classes, got {mapping!r}")
    names = {str(i): str(label).strip().lower() for i, label in mapping.items()}
    if set(names) == {"0", "1"}:
        for i in (0, 1):
            if (names[str(i)] in {"fake", "deepfake", "ai-generated", "artificial"}
                    and names[str(1-i)] in {"real", "authentic", "human"}):
                return i
    raise ValueError(f"Ambiguous image classifier labels: {mapping!r}")


def score(value):
    if isinstance(value, bool) or not isinstance(value, (float, int)) or not isfinite(value) or not 0 <= value <= 1:
        raise ValueError(f"Invalid fake score: {value!r}")
    return float(value)


def fake_probability(logits, mapping):
    if tuple(logits.shape) != (1, 2):
        raise ValueError("Expected one two-class prediction")
    return score(logits.float().softmax(dim=-1)[0, fake_index(mapping)].item())


def combine(vit, scene, face):
    """Original production rules, including override priority."""
    vit, scene = score(vit), score(scene)
    if face and vit >= .72:
        return vit
    if scene >= .70:
        return scene
    if not face and vit >= .80:
        return vit
    weight = .60 if face else .35
    return weight * vit + (1 - weight) * scene


def verdict(value, low=.42, high=.68):
    if not score(low) < score(high):
        raise ValueError("Invalid decision interval")
    value = score(value)
    return "real" if value <= low else "fake" if value >= high else "uncertain"
