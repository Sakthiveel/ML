"""
PRACTICE: Multiple-input linear regression

QUESTION
A power plant's electrical output changes with temperature, exhaust vacuum,
air pressure, and humidity. Using 9,568 recorded observations, learn a linear
rule that predicts electrical power output in megawatts (MW).

Your job is ONLY to implement the regression algorithm.
The data is already loaded and prepared for you by power_plant_data.py.
You do not need to edit or understand that helper to do this exercise.

WHAT YOU GET
inputs: one row per observation; four columns in this order:
   [temperature, exhaust vacuum, air pressure, humidity]
   The four measurements have already been rescaled to make training easier.
   There is no extra column of ones.
actual_power_outputs: one actual power output per row, still in MW.
inputs[i] and actual_power_outputs[i] belong to the same observation.

YOUR TASKS
1. Choose four weight guesses and a separate base_value, like the taxi base fare.
2. Write predictions using the four inputs and their weights, plus base_value.
3. Write the mean squared error loss against actual_power_outputs.
4. Calculate loss derivatives for the weights and the separate base_value.
   You can use Autograd, as in the taxi example.
5. Use gradient descent to update the four weights and base_value.
6. Print the starting loss, training progress, final loss, and learned weights.

This exercise uses the selected records for training. The reported loss describes
training fit only. Run power_plant_predict.py to evaluate unused records.
The weights correspond to the prepared input columns, not the original units.

SOURCE
UCI Combined Cycle Power Plant, Pinar Tufekci and Heysem Kaya (2014).
License: CC BY 4.0. https://doi.org/10.24432/C5002N
https://archive.ics.uci.edu/dataset/294/combined+cycle+power+plant

RUN IN WSL
    cd /home/shakthi/documents/ml
    uv sync
    uv run python exercises/linear_regression/power_plant_regression.py
"""

import autograd.numpy as np
from autograd import grad
from ml_playground.power_plant_data import load_training_data
from ml_playground.power_plant_model import save_model

TRAINING_RECORDS = 1900
inputs, actual_power_outputs, preparation = load_training_data(TRAINING_RECORDS)

print("inputs shape:", inputs.shape)  # (number of selected records, four measurements)
print(
    "actual_power_outputs shape:", actual_power_outputs.shape
)  # One actual power output per selected record
print("First prepared input row:", inputs[0])
print("Its actual power output:", actual_power_outputs[0], "MW")

# YOUR ALGORITHM STARTS HERE
# TODO: Initialize four weights and a separate base_value.
# TODO: Write predictions and MSE loss.
# TODO: Calculate the gradient and implement the training loop.
# TODO: Print progress and your final results.

w_temp = 2.0
w_exhaust_vacuum = 2.0
w_air_pressure = 4.0
w_humidity = 4.0
base = 4.0
TRAINING_STEPS = 400
LEARNING_RATE = 0.03


def g(w_temp, w_exhaust_vacuum, w_air_pressure, w_humidity, base):
    sum_of_squared_errors = 0
    for index in range(len(inputs)):
        [temperature, exhaust_vacuum, air_pressure, humidity] = inputs[index]
        predicted_power = (
            w_temp * temperature
            + w_exhaust_vacuum * exhaust_vacuum
            + w_air_pressure * air_pressure
            + w_humidity * humidity
            + base
        )
        error = predicted_power - actual_power_outputs[index]
        sum_of_squared_errors += error**2
    return sum_of_squared_errors / len(inputs)


w_temp_derivative = grad(g, 0)
w_exhaust_vacuum_derivative = grad(g, 1)
w_air_pressure_derivative = grad(g, 2)
w_humidity_derivative = grad(g, 3)
w_base_derivative = grad(g, 4)
initial_loss = g(w_temp, w_exhaust_vacuum, w_air_pressure, w_humidity, base)
print(f"\nTraining on {len(inputs)} records for {TRAINING_STEPS} steps.", flush=True)
print(f"Starting MSE: {initial_loss:.6f} MW squared", flush=True)

for i in range(1, TRAINING_STEPS + 1):
    w_temperature_gradient = w_temp_derivative(
        w_temp, w_exhaust_vacuum, w_air_pressure, w_humidity, base
    )
    w_exhaust_vacuum_gradient = w_exhaust_vacuum_derivative(
        w_temp, w_exhaust_vacuum, w_air_pressure, w_humidity, base
    )
    w_air_pressure_gradient = w_air_pressure_derivative(
        w_temp, w_exhaust_vacuum, w_air_pressure, w_humidity, base
    )
    w_humidity_gradient = w_humidity_derivative(
        w_temp, w_exhaust_vacuum, w_air_pressure, w_humidity, base
    )
    w_base_gradient = w_base_derivative(
        w_temp, w_exhaust_vacuum, w_air_pressure, w_humidity, base
    )

    w_temp = w_temp - LEARNING_RATE * w_temperature_gradient
    w_exhaust_vacuum = w_exhaust_vacuum - LEARNING_RATE * w_exhaust_vacuum_gradient
    w_air_pressure = w_air_pressure - LEARNING_RATE * w_air_pressure_gradient
    w_humidity = w_humidity - LEARNING_RATE * w_humidity_gradient
    base = base - LEARNING_RATE * w_base_gradient
    # Show the loss AFTER this update, without printing every step.
    if i == 1 or i % 50 == 0 or i == TRAINING_STEPS:
        current_loss = g(w_temp, w_exhaust_vacuum, w_air_pressure, w_humidity, base)
        print(f"Step {i}: MSE = {current_loss:.6f}", flush=True)

final_loss = g(w_temp, w_exhaust_vacuum, w_air_pressure, w_humidity, base)
print("\nFINAL RESULTS")
print(f"MSE: {initial_loss:.6f} -> {final_loss:.6f} MW squared")
print(f"RMSE: {final_loss**0.5:.6f} MW")
print(f"Temperature weight:    {w_temp:.6f}")
print(f"Exhaust vacuum weight: {w_exhaust_vacuum:.6f}")
print(f"Air pressure weight:   {w_air_pressure:.6f}")
print(f"Humidity weight:       {w_humidity:.6f}")
print(f"Base value:            {base:.6f}")

print("\nFIRST FIVE TRAINING RECORDS")
print(f"{'Record':>6} {'Actual MW':>12} {'Predicted MW':>14} {'Error MW':>12}")
for index in range(min(5, len(inputs))):
    temperature, exhaust_vacuum, air_pressure, humidity = inputs[index]
    predicted_power = (
        w_temp * temperature
        + w_exhaust_vacuum * exhaust_vacuum
        + w_air_pressure * air_pressure
        + w_humidity * humidity
        + base
    )
    actual_power = actual_power_outputs[index]
    print(
        f"{index + 1:>6} {actual_power:>12.2f} {predicted_power:>14.2f} "
        f"{predicted_power - actual_power:>+12.2f}"
    )
print("These results measure fit to the records used for training.")

# Save what was learned and the settings used to prepare the training inputs.
model_path = save_model(
    [w_temp, w_exhaust_vacuum, w_air_pressure, w_humidity],
    base,
    preparation,
    len(inputs),
)
print(f"\nSaved model: {model_path}")
print("Check unused records: python3 power_plant_predict.py")
