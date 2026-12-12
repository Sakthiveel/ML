"""Save/load digit logistic regression parameters and predict without training."""

import json
from math import exp, isfinite
from pathlib import Path

from ml_playground.paths import PROJECT_ROOT

MODEL_PATH = PROJECT_ROOT / "models" / "digit-logistic-regression.json"


def save_model(weights, base, training_steps, model_path=MODEL_PATH):
    """Save the learned numbers and the input/probability conventions."""
    model = {
        "model_type": "digit_logistic_regression",
        "weights": [float(weight) for weight in weights],
        "base": float(base),
        "image_shape": [8, 8],
        "pixel_order": "row-major",
        "pixel_divisor": 16.0,
        "probability_label": 1,
        "decision_threshold": 0.5,
        "training_steps": training_steps,
    }
    validate_model(model)
    contents = json.dumps(model, indent=2, allow_nan=False) + "\n"
    model_path = Path(model_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    model_path.write_text(contents, encoding="utf-8")
    return model_path


def validate_model(model):
    if (
        model.get("model_type") != "digit_logistic_regression"
        or model.get("image_shape") != [8, 8]
        or model.get("pixel_order") != "row-major"
        or model.get("pixel_divisor") != 16.0
        or model.get("probability_label") != 1
        or model.get("decision_threshold") != 0.5
    ):
        raise ValueError("This file does not describe the expected 8 by 8 digit model.")
    weights = model.get("weights")
    if not isinstance(weights, list) or len(weights) != 64:
        raise ValueError("The saved model must contain 64 weights.")
    for value in weights + [model.get("base")]:
        if not isinstance(value, (int, float)) or not isfinite(value):
            raise ValueError("Saved weights and base must be finite numbers.")


def load_model(model_path=MODEL_PATH):
    model_path = Path(model_path)
    if not model_path.is_file():
        raise FileNotFoundError("No saved digit model yet. Run uv run poe start first.")
    model = json.loads(model_path.read_text(encoding="utf-8"))
    validate_model(model)
    return model


def predict_digit(image_inputs, model):
    """Accept 64 ALREADY SCALED pixels (0 to 1); return probability of 1 and label."""
    if len(image_inputs) != 64:
        raise ValueError("Supply exactly 64 pixel values.")
    score = model["base"]
    for index in range(64):
        pixel = image_inputs[index]
        if (
            not isinstance(pixel, (int, float))
            or not isfinite(pixel)
            or not 0 <= pixel <= 1
        ):
            raise ValueError("Every scaled pixel must be a finite number from 0 to 1.")
        score += model["weights"][index] * pixel

    # Same weighted sum and stable sigmoid used during training.
    if score >= 0:
        probability_of_one = 1.0 / (1.0 + exp(-score))
    else:
        exponential = exp(score)
        probability_of_one = exponential / (1.0 + exponential)
    predicted_label = 1 if probability_of_one >= model["decision_threshold"] else 0
    return probability_of_one, predicted_label
