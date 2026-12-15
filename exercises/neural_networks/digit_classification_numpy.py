"""Classify handwritten zeros and ones using 64 pixels, 3 hidden neurons and 1 output.

Run from the project root with uv run poe start.
"""

import random

import autograd.numpy as np
from autograd import grad

from ml_playground.digit_data import NUMBER_OF_INPUTS, load_digit_data


class ImageClassficiationNetwork:
    name = "Hand Written 0 or 1 image classifier Model"

    def __init__(self, trainig_steps, training_inputs, learning_rate, training_labels):
        self.TRAINING_STEPS = trainig_steps
        self.LEARNING_RATE = learning_rate
        # One row per image, one column per pixel. Both arrays are reused every step.
        self.training_inputs = np.array(training_inputs, dtype=float)
        self.training_labels = np.array(training_labels, dtype=float)
        self.parameters = self.initialize_parameters()
        self.derivative = grad(self.cost_function, 0)

    @staticmethod
    def initialize_parameters():
        random_numbers = random.Random(42)

        def initial_weights(count):
            return [random_numbers.uniform(-0.1, 0.1) for _ in range(count)]

        # Each hidden neuron owns a row of 64 weights and one base.
        hidden_bases = np.array([3.0, 4.0, 4.0])
        hidden_weights = [initial_weights(NUMBER_OF_INPUTS) for _ in hidden_bases]
        return {
            "hidden_weights": np.array(hidden_weights),
            "hidden_bases": hidden_bases,
            "output_weights": np.array(initial_weights(len(hidden_bases))),
            "output_base": 12.0,
        }

    @staticmethod
    def sigmoid(score):
        # Equivalent to 1 / (1 + exp(-score)), including for large negative scores.
        return np.exp(-np.logaddexp(0.0, -score))

    @staticmethod
    def calculate_score(parameters, training_input):
        # @ pairs each image with each neuron's weights; .T turns the rows into columns.
        hidden_scores = training_input @ parameters["hidden_weights"].T
        hidden_activations = ImageClassficiationNetwork.sigmoid(
            hidden_scores + parameters["hidden_bases"]
        )
        # Combine the three activations to get one score per image.
        return (
            hidden_activations @ parameters["output_weights"]
            + parameters["output_base"]
        )

    @staticmethod
    def calculate_log_loss(score, actual_label):
        # For digit 1 the loss is log(1 + exp(-score)); for digit 0 use +score.
        signed_score = np.where(np.equal(actual_label, 1), -score, score)
        return np.logaddexp(0.0, signed_score)

    @staticmethod
    def cost_function(parameters, training_inputs, training_labels):
        scores = ImageClassficiationNetwork.calculate_score(parameters, training_inputs)
        losses = ImageClassficiationNetwork.calculate_log_loss(scores, training_labels)
        return np.mean(losses)

    def start_training(self):
        for step in range(self.TRAINING_STEPS):
            gradients = self.derivative(
                self.parameters, self.training_inputs, self.training_labels
            )
            # Autograd returns one matching gradient per weight and base.
            for name in self.parameters:
                self.parameters[name] = (
                    self.parameters[name] - self.LEARNING_RATE * gradients[name]
                )

            if step+1 == 1 or step+1 % 20 == 0 or step+1 == self.TRAINING_STEPS:
                current_loss = self.cost_function(
                    self.parameters, self.training_inputs, self.training_labels
                )
                print(f"Step {step+1}: Log Loss = {current_loss}")
        return 12


def main():
    training_inputs, training_labels, _, _ = load_digit_data()
    model = ImageClassficiationNetwork(200, training_inputs, 0.02, training_labels)
    model.start_training()
    return 0


if __name__ == "__main__":
    main()
