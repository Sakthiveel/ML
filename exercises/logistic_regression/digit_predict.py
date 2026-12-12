"""Use saved digit weights without retraining.

uv run poe predict                    # evaluate the entire held-out test set
uv run poe predict --limit 10          # evaluate the first 10 test images
uv run poe predict --test-index 5      # inspect just the sixth test image
uv run poe predict --image pixels.json # your own 8x8 image, raw pixels 0 to 16
"""

import argparse
import json
from math import isfinite
from pathlib import Path

from ml_playground.digit_data import load_digit_data, print_digit
from ml_playground.digit_model import load_model, predict_digit


def read_image(image_path, pixel_divisor):
    """Read a JSON list of 64 values, or eight rows of eight values."""
    pixels = json.loads(Path(image_path).read_text(encoding="utf-8"))
    if not isinstance(pixels, list):
        raise ValueError("The image JSON must contain a list of pixel values.")
    if len(pixels) == 8 and all(isinstance(row, list) for row in pixels):
        flattened_pixels = []
        for row in pixels:
            if len(row) != 8:
                raise ValueError("Each image row must contain eight pixel values.")
            for pixel in row:
                flattened_pixels.append(pixel)
        pixels = flattened_pixels
    if len(pixels) != 64:
        raise ValueError("The image must have exactly 64 pixels.")
    image_inputs = []
    for pixel in pixels:
        if (
            not isinstance(pixel, (int, float))
            or not isfinite(pixel)
            or not 0 <= pixel <= pixel_divisor
        ):
            raise ValueError(
                "Use raw pixel numbers from 0 to 16, with 0 as background."
            )
        image_inputs.append(pixel / pixel_divisor)
    return image_inputs


def evaluate_test_set(test_inputs, test_labels, model):
    """Check a set of images without changing the saved model."""
    correct_predictions = 0
    mistakes = []
    for index in range(len(test_inputs)):
        probability_of_one, predicted_label = predict_digit(test_inputs[index], model)
        actual_label = test_labels[index]
        if predicted_label == actual_label:
            correct_predictions += 1
        else:
            mistakes.append((index, actual_label, predicted_label, probability_of_one))

    number_of_images = len(test_inputs)
    accuracy = correct_predictions / number_of_images
    print(f"Test images: {number_of_images}")
    print(f"Correct: {correct_predictions}/{number_of_images}")
    print(f"Incorrect: {len(mistakes)}")
    print(f"Accuracy: {accuracy:.2%}")
    if mistakes:
        print("\nMistakes (test indexes start at 0):")
        for index, actual_label, predicted_label, probability_of_one in mistakes:
            print(
                f"  Index {index}: actual {actual_label}, predicted {predicted_label}"
                f" | Probability of digit 1: {probability_of_one:.2%}"
            )
    print("Used saved weights; no training performed.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument(
        "--test-index", type=int, help="Inspect one image by its zero-based test index"
    )
    selection.add_argument(
        "--limit", type=int, help="Evaluate the first N test images; default is all"
    )
    selection.add_argument(
        "--image", type=Path, help="JSON file of raw 0-16 pixel values"
    )
    args = parser.parse_args()
    try:
        model = load_model()
        if args.image is not None:
            image_inputs = read_image(args.image, model["pixel_divisor"])
            print(f"Input image: {args.image}")
        else:
            _, _, test_inputs, test_labels = load_digit_data()
            if args.test_index is None:
                if args.limit is not None:
                    if not 1 <= args.limit <= len(test_inputs):
                        raise ValueError(f"Limit must be from 1 to {len(test_inputs)}.")
                    test_inputs = test_inputs[: args.limit]
                    test_labels = test_labels[: args.limit]
                evaluate_test_set(test_inputs, test_labels, model)
                return
            if not 0 <= args.test_index < len(test_inputs):
                raise ValueError(
                    f"Test index must be from 0 to {len(test_inputs) - 1}."
                )
            image_inputs = test_inputs[args.test_index]
            print_digit(image_inputs, test_labels[args.test_index])

        probability_of_one, predicted_label = predict_digit(image_inputs, model)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(f"Probability of digit 1: {probability_of_one:.2%}")
    print(f"Probability of digit 0: {1 - probability_of_one:.2%}")
    print(f"Predicted digit: {predicted_label}")
    print("Used saved weights; no training performed.")


if __name__ == "__main__":
    main()
