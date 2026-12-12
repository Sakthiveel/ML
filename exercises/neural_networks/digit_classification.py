"""PRACTICE: Is this handwritten digit a 0 or a 1?

Paused exercise. Run from the project root:
    uv run python exercises/neural_networks/digit_classification.py

INPUT: one image, represented by 64 pixel values between 0.0 and 1.0.
ANSWER: a separate label, either 0 or 1.
GOAL: predict the probability that the image shows a 1.

Planned network, matching the layer sizes in your course slide:
    64 pixel inputs -> 25 hidden neurons -> 15 hidden neurons -> 1 output neuron
Each neuron calculates a weighted sum plus a base, then applies sigmoid.
Use one final average log loss and Autograd for all parameter gradients.
Use only training images when adjusting parameters; test images stay separate.

The data loading and terminal previews are ready. The network is yours to write.
Your existing power_plant_network_practice.py has the loops/parameter structure.
Your logistic_regression_autograd.py has compatible sigmoid and log-loss code.
"""

from ml_playground.digit_data import load_digit_data, print_digit

NUMBER_OF_INPUTS = 64
FIRST_HIDDEN_NEURONS = 25
SECOND_HIDDEN_NEURONS = 15
OUTPUT_NEURONS = 1


# Write your network functions here.
# First step only: create the first hidden layer's parameters.
# Each of its 25 neurons needs 64 weights and one base.
# Give different neurons different small random starting weights.


def main():
    training_inputs, training_labels, test_inputs, test_labels = load_digit_data()

    print("HANDWRITTEN DIGITS: 0 or 1")
    print(f"Training images: {len(training_inputs)}")
    print(f"Test images:     {len(test_inputs)} (reserved for evaluation)")
    print(f"Inputs per image: {len(training_inputs[0])}")
    print("Each image is a Python list; each label is a separate integer.")

    # Preview one training example of each digit. Do not use test images here.
    for wanted_label in [0, 1]:
        example_index = training_labels.index(wanted_label)
        print_digit(training_inputs[example_index], training_labels[example_index])

    print("\nFirst training image, flattened and scaled:")
    print(training_inputs[0])
    print("Its correct label:", training_labels[0])
    print("\nSetup ready. No model has been trained yet.")
    print("Next: give each of the first 25 neurons 64 weights and one base.")

    # Call your network/training functions here when you have written them.


if __name__ == "__main__":
    main()
