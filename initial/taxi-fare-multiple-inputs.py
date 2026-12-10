"""
WORKED EXAMPLE: Taxi fares with TWO inputs
==================================
Continue the scenario from taxi-fare-simple.py.

QUESTION
A taxi company charges a fixed starting fare, an amount per kilometre,
and an amount per minute spent waiting (for example, at traffic signals).
Waiting minutes means time spent waiting, NOT the total journey time.
You do not know any of these three charges. Learn them from the records below.

Then predict the fare for a 6.5 km trip with 4 minutes of waiting.
Also predict the fare for the same distance with 9 minutes of waiting.

These are NEW, invented teaching records for the extended scenario.
Recorded fares include small variations, so do not expect zero training loss.

BRIEF THEORY
1. Inputs (features) describe a trip; parameters describe the learned rule.
   Old example: one input (distance), two parameters (base fare and km rate).
   This example: two inputs, THREE parameters. The base fare is not an input.
   The actual fare is the target/output, not another input.

2. The model is:
   predicted_fare = base_fare + price_per_km * distance_km
                             + price_per_waiting_minute * waiting_minutes
   In symbols: y_hat = b + w1*x1 + w2*x2.
   This is multiple linear regression: multiple inputs, one numeric output.
   With two inputs the predictions form a plane instead of a line.

3. Each coefficient describes a change while the OTHER input stays fixed.
   price_per_km: predicted extra rupees for one extra km at the same waiting time.
   price_per_waiting_minute: predicted extra rupees for one extra waiting minute
   at the same distance. The intercept is the prediction when both inputs are 0.

4. Use mean squared error (MSE):
   loss = sum((predicted_fare - actual_fare)**2 for every trip) / number_of_trips
   Each prediction uses BOTH inputs. There is one shared loss, not one per input.

5. Gradient descent adjusts all three parameters to reduce that shared loss:
   new_parameter = current_parameter - learning_rate * partial_derivative
   A partial derivative measures how loss changes with one parameter when
   the other parameters are held fixed.
   Compute all three derivatives at the SAME current parameter values before
   updating any parameter. The trip records stay fixed throughout training.

6. Vectorization: X stores one trip per row and one feature per column.
   Add a column of ones for the intercept. X @ weights predicts every fare.
   grad(loss) returns all parameter derivatives as one vector. Use
   autograd.numpy for numerical operations so Autograd can track them.

7. Larger feature values can require a smaller learning rate. If loss explodes,
   lower it. If loss barely changes, inspect your gradients and training length.
   Feature scaling can help when inputs have very different numerical scales;
   it is optional here. A useful starting learning rate is 0.001.

8. The records deliberately vary waiting time separately from distance.
   If waiting time were always exactly twice distance, the data could not
   uniquely separate the two rates. Notice the repeated distances below.

IMPLEMENTED STEPS
1. Choose float initial guesses for all three parameters.
2. Compute predictions with matrix multiplication and the mean squared error.
3. Create one gradient function returning all parameter derivatives.
4. Write gradient descent. Print initial loss, occasional progress, and final
   loss and parameter values. Start with 10,000 steps; inspect convergence.
5. Make the two requested predictions using the learned parameters.
6. Explain their difference: which input changed, and which coefficient
   determines how much the prediction changes?
7. Check: does a lower training MSE prove accuracy on unseen trips? Explain.

The implementation below learns the parameters from initial guesses.

Run in WSL:
    cd /home/shakthi/documents/ml/initial
    source /home/shakthi/documents/ml/.venv/bin/activate
    python3 taxi-fare-multiple-inputs.py
"""

import autograd.numpy as np
from autograd import grad

# Each row: (distance in km, waiting time in minutes, actual fare in rupees).
trips = [
    (1.0, 0.0, 51.0),
    (1.0, 4.0, 57.0),
    (2.0, 1.0, 61.0),
    (2.0, 6.0, 73.0),
    (3.0, 0.0, 69.0),
    (3.0, 5.0, 81.0),
    (4.0, 2.0, 85.0),
    (5.0, 7.0, 103.0),
    (6.0, 1.0, 103.0),
    (6.0, 8.0, 115.0),
    (7.0, 3.0, 115.0),
    (8.0, 5.0, 131.0),
]

# All columns except the last are inputs; the last column is the target.
# This layout also works with more inputs: add their columns before the target.
data = np.array(trips)
inputs = data[:, :-1]       # Shape: (12 trips, 2 input features)
actual_fares = data[:, -1]  # Shape: (12,)

# The leading 1 multiplies the base fare in every prediction.
# X has shape (12, 3): each row is [1, distance_km, waiting_minutes].
X = np.column_stack((np.ones(len(data)), inputs))

# Initial guesses for PARAMETERS, in the same order as the columns of X.
# For d inputs, supply d + 1 guesses. The loss and update code stay the same.
weights = np.array([20.0, 5.0, 1.0])  # [base fare, km rate, waiting rate]
learning_rate = 0.005
training_steps = 10000


def loss(weights):
    predicted_fares = X @ weights  # (12, 3) @ (3,) -> (12,) predictions
    errors = predicted_fares - actual_fares  # One output error per trip
    return np.mean(errors ** 2)  # One scalar loss across all trips


# A single call returns [d_loss/d_base, d_loss/d_km, d_loss/d_waiting].
gradient = grad(loss)
initial_loss = loss(weights)
print("Parameter order: [base fare, price per km, price per waiting minute]")
print("Starting parameters:", weights)
print(f"Initial MSE: {initial_loss:.6f}")

# Only training iterations need a loop; trips and parameters are vectorized.
for step in range(1, training_steps + 1):
    gradients = gradient(weights)  # All derivatives at the same current weights
    new_weights = weights - learning_rate * gradients

    if step <= 3:
        print(f"\nStep {step}: weights - learning_rate * loss gradient")
        print("  Current weights:", weights)
        print("  Loss gradient:  ", gradients)
        print("  New weights:    ", new_weights)

    weights = new_weights

    if step <= 3 or step % 2000 == 0:
        print(f"After step {step}: MSE={loss(weights):.6f}, weights={weights}")

final_loss = loss(weights)
# Unpack only for the human-readable taxi rule, not for training.
base_fare, price_per_km, price_per_waiting_minute = weights
print("\nLEARNED RULE")
print(f"fare = {base_fare:.6f} + {price_per_km:.6f} * distance_km "
      f"+ {price_per_waiting_minute:.6f} * waiting_minutes")
print(f"Final training MSE: {final_loss:.6f} rupees squared")
print(f"Training RMSE: Rs {np.sqrt(final_loss):.6f}")

# Predict both new trips at once. Keep the same column order and leading 1.
new_trips = np.array([
    [1.0, 6.5, 4.0],
    [1.0, 6.5, 9.0],
])
predicted_fares = new_trips @ weights
fare_4_minutes, fare_9_minutes = predicted_fares
print(f"\n6.5 km with 4 minutes waiting: Rs {fare_4_minutes:.2f}")
print(f"6.5 km with 9 minutes waiting: Rs {fare_9_minutes:.2f}")
print(f"Difference: Rs {fare_9_minutes - fare_4_minutes:.2f}")

# Distance is unchanged: five extra waiting minutes add 5 * weights[2].
print("Only waiting time changed: difference = 5 * learned waiting rate.")
# Training fit alone does not prove accuracy on unseen trips.
print("Training MSE is not test performance; evaluate on separate unseen trips.")
