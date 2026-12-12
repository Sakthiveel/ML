"""PRACTICE: classify handwritten 0 or 1 using logistic regression.

Run from the project root: uv run poe start

One image = 64 pixel values, each between 0.0 and 1.0.
One label = the correct digit, 0 or 1, kept separate from the inputs.

Model: 64 pixels -> one weighted sum plus base -> sigmoid -> probability of 1.
Parameters: 64 weights and one base (65 learned numbers altogether).
Use average log loss to measure mistakes and Autograd to calculate gradients.
Keep the implementation as plain Python lists and loops.

Data preparation is complete. Write the model yourself, one step at a time.
The existing logistic_regression_autograd.py is a reference for sigmoid/log loss.
"""

from ml_playground.digit_data import load_digit_data, print_digit
from ml_playground.digit_model import save_model
import random
from autograd import grad
from autograd.numpy import exp, log

NUMBER_OF_INPUTS = 64


# Write your model functions here.
# First step: create a list containing 64 floating-point weights and one base.
# Next, write calculate_score(image_inputs, weights, base).
# It should return one weighted sum plus base for ONE image.


def main():
    training_inputs, training_labels, test_inputs, test_labels = load_digit_data()

    print("LOGISTIC REGRESSION: handwritten 0 or 1")
    print(f"Training images: {len(training_inputs)}")
    print(f"Test images:     {len(test_inputs)} (reserved for evaluation)")
    print(f"Inputs per image: {len(training_inputs[0])}")
    print("Model parameters: 64 weights and one base.")

    # Preview training images only. Keep test images for final evaluation.
    for wanted_label in [0, 1]:
        example_index = training_labels.index(wanted_label)
        print_digit(training_inputs[example_index], training_labels[example_index])

    print("\nFirst training image, flattened and scaled:")
    print(training_inputs[0])
    print("Its correct label:", training_labels[0])
    print("\nStarting training...", flush=True)

    # Call your model/training functions here when you have written them.
    model = ImageClassificationModel(288, training_inputs, 0.02, training_labels)
    model.start_training()
    saved_path = save_model(model.weights, model.base, model.TRAINING_STEPS)
    print(f"Saved trained model: {saved_path}")
    print("Next time, run uv run poe predict to predict without training.")


class ImageClassificationModel:
    name = "Hand Written 0 or 1 image classifier Model"

    def __init__(self, trainig_steps, training_inputs, learning_rate, training_labels):
        self.TRAINING_STEPS = trainig_steps
        self.LEARNING_RATE = learning_rate
        self.weights = self.init_strict_random_list(NUMBER_OF_INPUTS)
        self.base = self.random_strictly_between()
        self.weights_derivative = grad(ImageClassificationModel.cost_function, 0)
        self.base_derivative = grad(ImageClassificationModel.cost_function, 1)
        self.training_inputs = training_inputs
        self.training_labels = training_labels

    @staticmethod
    def random_strictly_between() -> float:
        val = 0.0
        while val == 0.0:
            val = random.random()
        return val

    @staticmethod
    def init_strict_random_list(n: int) -> list[float]:
        return [ImageClassificationModel.random_strictly_between() for _ in range(n)]

    @staticmethod
    def cost_function(weights, base, training_inputs, training_labels):
        total_loss = 0.0
        for index in range(len(training_inputs)):
            score = ImageClassificationModel.calculate_score(
                weights, training_inputs[index], base
            )  # Read the image at this position.
            actual_label = training_labels[index]
            total_loss += ImageClassificationModel.calculate_log_loss(
                score, actual_label
            )
        return total_loss / len(training_inputs)

    @staticmethod
    def calculate_log_loss(score, actual_label):
        # Our rule: sigmoid(score) is the probability of digit 1.
        image_one_probability = ImageClassificationModel.sigmoid(score)
        # The remaining probability belongs to digit 0.
        image_zero_probability = ImageClassificationModel.sigmoid(-score)

        if actual_label == 1:
            probability_of_actual_outcome = image_one_probability
        else:
            probability_of_actual_outcome = image_zero_probability
        if probability_of_actual_outcome == 0.0:
            return abs(score)
        return -log(probability_of_actual_outcome)

    @staticmethod
    def sigmoid(score):
        if score >= 0:
            return 1.0 / (1.0 + exp(-score))
        exponential = exp(score)
        return exponential / (1.0 + exponential)

    @staticmethod
    def calculate_score(weights, training_input, base):
        middle_proc = 0.0
        for index in range(
            len(weights)
        ):  # weights and training_inputs size must be equal
            middle_proc += weights[index] * training_input[index]
        return middle_proc + base

    def start_training(self):
        for step in range(1, self.TRAINING_STEPS + 1):
            weight_gradients = self.weights_derivative(
                self.weights, self.base, self.training_inputs, self.training_labels
            )
            base_gradient = self.base_derivative(
                self.weights, self.base, self.training_inputs, self.training_labels
            )

            updated_weights = []
            for index in range(len(self.weights)):
                # Each weight uses the gradient at the same list position.
                updated_weight = (
                    self.weights[index] - self.LEARNING_RATE * weight_gradients[index]
                )
                updated_weights.append(updated_weight)
            self.weights = updated_weights
            self.base = self.base - self.LEARNING_RATE * base_gradient

            if step % 30 == 0:
                current_loss = self.cost_function(
                    self.weights, self.base, self.training_inputs, self.training_labels
                )
                print(
                    f"Step {step}/{self.TRAINING_STEPS} | Log loss: {current_loss:.6f}",
                    flush=True,
                )
        return 12


if __name__ == "__main__":
    main()
