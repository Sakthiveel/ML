# Practice: distinguish handwritten 0 from handwritten 1

Paused exercise. Run `uv run python exercises/neural_networks/digit_classification.py`
from `/home/shakthi/documents/ml` when you return to it.
Write your code in `exercises/neural_networks/digit_classification.py`.
The starter currently displays training examples and their pixel values.

## Your inputs

`training_inputs[0]` is one image: a list of 64 pixel values between 0 and 1.
`training_labels[0]` is its correct answer: the digit 0 or 1.
They refer to the same example because their positions match.
The label is never included among the 64 inputs.

An image is just a grid of numbers. Flattening puts its rows into one long list.
Input positions 0 through 7 are the first row, 8 through 15 are the second row,
and so on. Pixel positions must keep this same order for every picture.

## The network you will build

`64 inputs -> 25 hidden neurons -> 15 hidden neurons -> 1 output neuron`

Each first-layer neuron sees all 64 pixels. Each second-layer neuron sees all
25 results from the first layer. The final neuron sees the 15 second-layer results.
A neuron has one weight per incoming value and one base.

Use sigmoid after each neuron's weighted sum plus base. Your existing logistic
regression exercise already contains it; you do not need to derive its mathematics.
The final output represents the probability of digit 1. For example, 0.8 means
the model assigns an 80% probability to 1. For evaluation, use 0.5 as the cutoff.
Train using average log loss on probabilities, not thresholded decisions.
Autograd will calculate the gradients. Keep your network code as lists and loops.

Use `training_inputs` and `training_labels` to learn. Keep `test_inputs` and
`test_labels` for checking the completed model, without updating its parameters.
The full course-sized network can be slow with Python loops and Autograd;
when first checking training, use a small subset of the training set only.

## First step

Create parameters for the first hidden layer: 25 neurons, each with 64 weights
and one base. Start weights with small random values so neurons differ.
You can copy the parameter structure from `power_plant_network_practice.py`.
The neural-network solution has deliberately not been filled in.
