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
import random
from autograd import grad
from autograd.numpy import exp, log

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
    image_classifier_network = ImageClassficiationNetwork(200, training_inputs, 0.02, training_labels)
    image_classifier_network.start_training()
    return 0


class ImageClassficiationNetwork:
    name = "Hand Written 0 or 1 image classifier Model"

    def __init__(self, trainig_steps, training_inputs, learning_rate, training_labels):
        self.TRAINING_STEPS = trainig_steps
        self.LEARNING_RATE = learning_rate
        self.training_inputs = training_inputs
        self.training_labels = training_labels
        self.parameters = self.initialize_parameters()
        self.derivative = grad(ImageClassficiationNetwork.cost_function, 0)

    @staticmethod
    def initialize_parameters():
        def initial_weights(size):
            # A fixed seed gives repeatable starting guesses.
            random_numbers = random.Random(42)  # Just random seed value
            weights = []
            for i in range(size):
                weights.append(
                    random_numbers.uniform(-0.1, 0.1)
                )  # todo: please verify is this initalization is right
            return weights

        parameters = {
            "layer_1": {
                "neuron_1": {
                    "weights": initial_weights(64), # todo: verify is this correct size
                    "base": 3,  # todo: no fucking clue in terms of what I need to chose initializing value for base
                },
                "neuron_2": {"weights": initial_weights(64), "base": 4},
                "neuron_3": {"weights": initial_weights(64), "base": 4},
            },
            'output_layer':{
                'weights': initial_weights(3),
                'base': 12
            }
        }

        return parameters

    @staticmethod
    def calculate_neuron_output(input_values, neuron_parameters):
        output = 0.0
        for index in range(len(input_values)):
            output += input_values[index] * neuron_parameters["weights"][index]
        return output + neuron_parameters["base"]

    @staticmethod
    def random_strictly_between() -> float:
        val = 0.0
        while val == 0.0:
            val = random.random()
        return val

    @staticmethod
    def init_strict_random_list(n: int) -> list[float]:
        return [ImageClassficiationNetwork.random_strictly_between() for _ in range(n)]

    @staticmethod
    def cost_function(parameters, training_inputs, training_labels):
        total_loss = 0.0
        for index in range(len(training_inputs)):
            score = ImageClassficiationNetwork.calculate_score(
                parameters, training_inputs[index]
            )  # Read the image at this position.
            actual_label = training_labels[index]
            total_loss += ImageClassficiationNetwork.calculate_log_loss(
                score, actual_label
            )
        return total_loss / len(training_inputs)

    @staticmethod
    def calculate_log_loss(score, actual_label):
        # Our rule: sigmoid(score) is the probability of digit 1.
        image_one_probability = ImageClassficiationNetwork.sigmoid(score)
        # The remaining probability belongs to digit 0.
        image_zero_probability = ImageClassficiationNetwork.sigmoid(-score)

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
    def calculate_score(parameters, training_input):
        layer_1_total_score = []
        for neuron_name in ['neuron_1','neuron_2', 'neuron_3']:
            neuron_score = 0
            for index in range(len(parameters['layer_1'][neuron_name]['weights'])):
                neuron_score += parameters['layer_1'][neuron_name]['weights'][index] * training_input[index] 
            neuron_score += parameters['layer_1'][neuron_name]['base']
            layer_1_total_score.append(neuron_score)
            neuron_score = 0
        output_layer_score = 0
        for index in range(len(layer_1_total_score)):
             output_layer_score += parameters['output_layer']['weights'][index] * layer_1_total_score[index]
        output_layer_score += parameters['output_layer']['base']
        return output_layer_score


    def start_training(self):
        for step in range(self.TRAINING_STEPS+1):
             gradients = self.derivative(self.parameters, self.training_inputs, self.training_labels)

             updated_parameters = {
                 'layer_1': {
                     
                 },
                 'output_layer': {
                     'weights': [],
                     'base':1
                 }
             }

             for neuron_name in ['neuron_1', 'neuron_2', 'neuron_3']:
                 updated_neuron_weights = []
                 for index in range(len(self.parameters['layer_1'][neuron_name]['weights'])):
                     current_weight = self.parameters['layer_1'][neuron_name]['weights'][index]
                     weight_gradient = gradients['layer_1'][neuron_name]['weights'][index]
                     updated_weight = current_weight - self.LEARNING_RATE * weight_gradient
                     updated_neuron_weights.append(updated_weight)
                 current_neuron_base = self.parameters['layer_1'][neuron_name]['base']
                 base_gradient = gradients['layer_1'][neuron_name]['base']
                 updated_base = current_neuron_base - self.LEARNING_RATE * base_gradient    
                 updated_parameters['layer_1'] = {
                     'weights': updated_neuron_weights,
                     'base': updated_base
                 }

                 output_layer_weights = []   
                 for index in range(len(self.parameters['output_layer']['weights'])):
                     current_weight = self.parameters['output_layer']['weights'][index]
                     weight_gradient = gradients['output_layer']['weights'][index]
                     updated_weight = current_weight - self.LEARNING_RATE * weight_gradient
                     output_layer_weights.append(updated_weight) # todo: please verify is this code works

                 current_base = self.parameters['output_layer']['base']
                 base_gradient = gradients['output_layer']['base']
                 updated_base = current_base - self.LEARNING_RATE * base_gradient
                 updated_parameters['output_layer'] = {
                     'weights': output_layer_weights,
                     'base': updated_base
                 }

                 self.parameters = updated_parameters   
                 if (step == 1 or step % 20 == 0):
                     current_loss = self.cost_function(self.parameters, self.training_inputs, self.training_labels)
                     print(f"Step {step}: Log Loss = {current_loss}")       

        return 12


if __name__ == "__main__":
    main()
