"""
A SMALL LINEAR NEURAL NETWORK: Predict power output in MW

Problem: predict power from temperature, exhaust vacuum, pressure, and humidity.
The existing data helper prepares 50 observations; focus on the network here.

Data flow for ONE observation:
    four measurements -> hidden neuron 1 -> first hidden output
    four measurements -> hidden neuron 2 -> second hidden output
    both hidden outputs -> output neuron -> predicted power

Each neuron calculates a weighted sum plus its own base value.
The hidden neurons each have four weights and one base.
The output neuron has two weights and one base: 13 learned numbers in total.
Only the final prediction is compared with the actual power output.
One MSE loss trains every neuron together.

Parameters are stored by name, using Python dictionaries and lists:
    parameters['hidden_neuron_1']['weights']  contains four weights
    parameters['hidden_neuron_1']['base']     contains one base value
The other two neurons have the same structure.
Autograd returns derivatives organized under these same names.

Read the functions in order:
    initialize_parameters -> calculate_neuron_output -> predict_power
    -> cost_function -> train

This uses ordinary Python arithmetic, lists, dictionaries, and loops.
Autograd calculates derivatives. The existing data helper handles file loading.
With no nonlinear activation, this network is equivalent to linear regression.
The goal here is to understand layers and their shared training process.

Dataset: UCI Combined Cycle Power Plant, Tufekci and Kaya (2014), CC BY 4.0.
https://doi.org/10.24432/C5002N

Run in your activated ML environment:
    uv run python exercises/neural_networks/power_plant_network_practice.py
"""

import random
from math import isfinite
from autograd import grad
from ml_playground.power_plant_data import load_training_data

TRAINING_RECORDS = 50
TRAINING_STEPS = 2000
LEARNING_RATE = 0.001
RANDOM_SEED = 42


def initialize_parameters(actual_power_outputs):
    # A fixed seed gives repeatable starting guesses.
    random_numbers = random.Random(RANDOM_SEED)
    parameters = {}

    for name in ["hidden_neuron_1", "hidden_neuron_2", "output_neuron"]:
        if name == "output_neuron":
            number_of_inputs = 2
            # A reasonable starting level; this base is still updated in training.
            starting_base = sum(actual_power_outputs) / len(actual_power_outputs)
        else:
            number_of_inputs = 4
            starting_base = 0.0

        weights = []
        for index in range(number_of_inputs):
            weights.append(random_numbers.uniform(-0.1, 0.1))

        parameters[name] = {"weights": weights, "base": starting_base}

    return parameters


def calculate_neuron_output(input_values, neuron_parameters):
    # One weight per incoming value, plus this neuron's base.
    output = 0.0
    for index in range(len(input_values)):
        output += input_values[index] * neuron_parameters["weights"][index]
    return output + neuron_parameters["base"]


def predict_power(measurements, parameters):
    # Both hidden neurons receive the SAME four measurements.
    first_hidden_output = calculate_neuron_output(
        measurements, parameters["hidden_neuron_1"]
    )
    second_hidden_output = calculate_neuron_output(
        measurements, parameters["hidden_neuron_2"]
    )

    # The output neuron receives only the TWO hidden results.
    hidden_outputs = [first_hidden_output, second_hidden_output]
    predicted_power = calculate_neuron_output(
        hidden_outputs, parameters["output_neuron"]
    )
    return predicted_power


def cost_function(parameters, inputs, actual_power_outputs):
    # Parameters are explicit arguments, so Autograd can follow their effect.
    sum_of_squared_errors = 0.0
    for index in range(len(inputs)):
        predicted_power = predict_power(inputs[index], parameters)
        error = predicted_power - actual_power_outputs[index]
        sum_of_squared_errors += error**2
    return sum_of_squared_errors / len(inputs)


def train(parameters, inputs, actual_power_outputs, steps, learning_rate):
    # Argument 0 is parameters. Inputs and actual answers stay fixed.
    calculate_gradients = grad(cost_function, 0)
    initial_loss = cost_function(parameters, inputs, actual_power_outputs)
    print(f"Starting MSE: {initial_loss:.6f}", flush=True)

    for step in range(1, steps + 1):
        # One call computes derivatives for ALL weights and bases.
        gradients = calculate_gradients(parameters, inputs, actual_power_outputs)
        updated_parameters = {}

        for neuron_name in parameters:
            neuron = parameters[neuron_name]
            neuron_gradients = gradients[neuron_name]
            updated_weights = []

            for index in range(len(neuron["weights"])):
                current_weight = neuron["weights"][index]
                weight_gradient = neuron_gradients["weights"][index]
                updated_weight = current_weight - learning_rate * weight_gradient
                if not isfinite(updated_weight):
                    raise ValueError("Training became unstable. Reduce LEARNING_RATE.")
                updated_weights.append(float(updated_weight))

            updated_base = neuron["base"] - learning_rate * neuron_gradients["base"]
            if not isfinite(updated_base):
                raise ValueError("Training became unstable. Reduce LEARNING_RATE.")
            updated_parameters[neuron_name] = {
                "weights": updated_weights,
                "base": float(updated_base),
            }

        # Replace the parameters only after calculating all the updates.
        parameters = updated_parameters

        if step == 1 or step % 200 == 0 or step == steps:
            current_loss = cost_function(parameters, inputs, actual_power_outputs)
            if not isfinite(current_loss):
                raise ValueError("Loss became nonfinite. Reduce LEARNING_RATE.")
            print(f"Step {step}: MSE = {current_loss:.6f}", flush=True)

    return parameters


def print_results(parameters, inputs, actual_power_outputs):
    final_loss = cost_function(parameters, inputs, actual_power_outputs)
    print(f"\nFinal training MSE: {final_loss:.6f}")

    for neuron_name in parameters:
        print(f"\n{neuron_name}")
        print("  Weights:", parameters[neuron_name]["weights"])
        print("  Base:", parameters[neuron_name]["base"])

    print("\nFIRST FIVE TRAINING PREDICTIONS")
    for index in range(min(5, len(inputs))):
        predicted_power = predict_power(inputs[index], parameters)
        actual_power = actual_power_outputs[index]
        error = predicted_power - actual_power
        print(
            f"Actual: {actual_power:.2f} MW | "
            f"Predicted: {predicted_power:.2f} MW | Error: {error:+.2f} MW"
        )
    print("These are training results, not an evaluation on unseen records.")


def main():
    inputs, actual_power_outputs, preparation = load_training_data(TRAINING_RECORDS)
    # Convert the data helper's arrays into plain Python lists.
    inputs = inputs.tolist()
    actual_power_outputs = actual_power_outputs.tolist()

    parameters = initialize_parameters(actual_power_outputs)
    print(f"Training three neurons on {len(inputs)} observations.")
    parameters = train(
        parameters, inputs, actual_power_outputs, TRAINING_STEPS, LEARNING_RATE
    )
    print_results(parameters, inputs, actual_power_outputs)


if __name__ == "__main__":
    main()
