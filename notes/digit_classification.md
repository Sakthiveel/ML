# Practice: handwritten 0 or 1 with logistic regression

Run `uv run poe start` from `/home/shakthi/documents/ml`.
Write your code in `exercises/logistic_regression/digit_classification.py`.
The starter displays examples; the classifier is yours to write.

## The data is already prepared

`training_inputs[0]` contains one image's 64 pixel values, between 0 and 1.
`training_labels[0]` is its correct digit: 0 or 1.
Images and labels match by position. The label is not included in the inputs.
Each image is read left to right, top to bottom into one plain Python list.
There are 288 training images and 72 separate test images.

## One logistic regression model

`64 pixels -> weighted sum + base -> sigmoid -> probability of digit 1`

Each pixel position gets one weight. The entire model has one base.
That means 64 weights + 1 base = 65 numbers to learn.
The same weights and base are used for every image.

For example, a final probability of 0.8 means the model assigns an 80% probability
to digit 1. For evaluation, a probability of at least 0.5 gives predicted label 1;
otherwise the predicted label is 0.

Use average log loss and Autograd when you reach training. Keep probabilities
for the loss calculation; use the cutoff only when checking predicted labels.
Your existing `logistic_regression_autograd.py` contains sigmoid and log loss
you can reuse without deriving them again. It runs training when imported, so
copy the relevant functions rather than importing that exercise.
Use plain Python lists and loops. Train only on the training set.

## First step

Create a list of 64 floating-point weights and a separate floating-point base.
Then write `calculate_score(image_inputs, weights, base)` for one image.
It should multiply each pixel by its matching weight, add those products, and
add the base. Return that one number. We will add sigmoid after this works.

The neural-network starter remains in `exercises/neural_networks/` for later.
Its original problem statement is in `notes/digit_neural_network.md`.
