"""Prepare handwritten 0/1 images. No neural-network code here.

Source: https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html
The dataset ships with scikit-learn; loading it does not require internet access.
"""

from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

IMAGE_WIDTH = 8
NUMBER_OF_INPUTS = 64
MAXIMUM_PIXEL_VALUE = 16.0


def load_digit_data():
    """Return training_inputs, training_labels, test_inputs, test_labels.

    Each image becomes a plain list of 64 Python floats, in row order.
    Labels are separate Python integers: 0 or 1.
    The same 80/20 split is returned every time; both sets contain both digits.
    """
    digits = load_digits(n_class=2)
    raw_images = digits.data.tolist()
    actual_labels = digits.target.tolist()
    image_inputs = []

    for raw_image in raw_images:
        scaled_pixels = []
        for pixel_value in raw_image:
            # Fixed scale: 0 means background, 1 means strongest stroke.
            scaled_pixels.append(pixel_value / MAXIMUM_PIXEL_VALUE)
        image_inputs.append(scaled_pixels)

    # Shuffle complete image/label pairs together and reserve 20% for testing.
    # stratify keeps roughly the same proportion of each digit in both sets.
    training_inputs, test_inputs, training_labels, test_labels = train_test_split(
        image_inputs,
        actual_labels,
        test_size=0.2,
        random_state=42,
        stratify=actual_labels,
    )
    return training_inputs, training_labels, test_inputs, test_labels


def print_digit(image_inputs, actual_label):
    """Show one image in the terminal, then its 8 rows of original pixel values."""
    if len(image_inputs) != NUMBER_OF_INPUTS:
        raise ValueError("An 8 by 8 image must have exactly 64 pixel values.")

    shades = " .:-=+*#%@"
    print(f"\nCorrect digit: {actual_label}")
    print("+" + "-" * (IMAGE_WIDTH * 2) + "+")
    for row_number in range(IMAGE_WIDTH):
        row_text = ""
        for column_number in range(IMAGE_WIDTH):
            pixel_index = row_number * IMAGE_WIDTH + column_number
            pixel_value = image_inputs[pixel_index]
            shade_index = round(pixel_value * (len(shades) - 1))
            row_text += shades[shade_index] * 2
        print("|" + row_text + "|")
    print("+" + "-" * (IMAGE_WIDTH * 2) + "+")

    print("Original pixel values (0 = background, 16 = strongest stroke):")
    for row_number in range(IMAGE_WIDTH):
        row_values = []
        for column_number in range(IMAGE_WIDTH):
            pixel_index = row_number * IMAGE_WIDTH + column_number
            original_value = round(image_inputs[pixel_index] * MAXIMUM_PIXEL_VALUE)
            row_values.append(f"{original_value:2d}")
        print(" ".join(row_values))
