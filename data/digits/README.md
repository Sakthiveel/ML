# Handwritten zeroes and ones

Source: [scikit-learn digits](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html),
derived from the [UCI Optical Recognition of Handwritten Digits dataset](https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits).
This is practice data, not a claim to reproduce the course's exact dataset.

The source data is bundled with the installed scikit-learn package. No separate
download, image files, or internet connection is needed when running the exercise.
This folder documents the dataset; it does not duplicate the library's copy.

`src/ml_playground/digit_data.py` selects digits 0 and 1, converts them to plain
Python lists, divides each pixel by 16, and returns a fixed 80/20 train/test split.
Both sets contain both digits. Images and labels are shuffled together.

- Each source image: 8 rows by 8 columns, values from 0 to 16.
- Each network input: 64 floats from 0.0 to 1.0, read left to right, top to bottom.
- Each target label: integer 0 or 1, stored separately from the inputs.
- Pixel 0 means background; larger values mean a stronger handwritten stroke.
- Pixel intensity and the digit label are different things.
- Splitting uses `random_state=42` and `stratify=actual_labels` for repeatability.
- Scaling uses the fixed pixel range, not statistics learned from test images.

The slide uses a different pixel range and background convention. Consistent
representation is what matters; don't divide this dataset by 255.
