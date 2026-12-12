# In WSL:
# uv sync
# uv run python exercises/optimization/gradient_descent_simple.py

from autograd import grad

# Each pair is (input, correct answer).
examples = [(1.0, 2.2), (2.0, 3.8), (3.0, 6.1), (4.0, 7.9), (5.0, 10.2)]


# This is the only function we write. It measures how bad a particular line is.
def loss(slope, intercept):
    sum_of_squared_errors = 0.0
    for input_value, correct_answer in examples:
        predicted_answer = slope * input_value + intercept
        error = predicted_answer - correct_answer
        sum_of_squared_errors += error**2
    return sum_of_squared_errors / len(examples)


# Library setup: make two callable derivatives of loss(slope, intercept).
# Argument 0 is slope. Argument 1 is intercept. That's all the 0 and 1 mean.
slope_derivative = grad(loss, 0)
intercept_derivative = grad(loss, 1)

# Starting guesses. Use decimals because Autograd differentiates real values.
slope = 2.0
intercept = 3.0
learning_rate = 0.01
training_steps = 3

print(
    f"Before training: slope={slope:.6f}, intercept={intercept:.6f}, loss={loss(slope, intercept):.6f}"
)

for step in range(1, training_steps + 1):
    # Ask the library for the derivatives at our CURRENT location.
    slope_gradient = slope_derivative(slope, intercept)
    intercept_gradient = intercept_derivative(slope, intercept)

    # Your rule: W_new = W_old - learning_rate * derivative_at_W_old.
    # We have two parameters, so apply it to each. Both gradients above were
    # evaluated BEFORE either parameter changes.
    new_slope = slope - learning_rate * slope_gradient
    new_intercept = intercept - learning_rate * intercept_gradient

    if step <= 3 or step == training_steps:
        print(f"\nStep {step}")
        print(
            f"  slope:     {slope:.6f} - {learning_rate} * ({slope_gradient:.6f}) = {new_slope:.6f}"
        )
        print(
            f"  intercept: {intercept:.6f} - {learning_rate} * ({intercept_gradient:.6f}) = {new_intercept:.6f}"
        )
        print(
            f"  loss: {loss(slope, intercept):.6f} -> {loss(new_slope, new_intercept):.6f}"
        )

    slope = new_slope
    intercept = new_intercept
    # The next iteration checks this new location and takes another step.

print(f"\nFinal rule: answer = {slope:.6f} * input + {intercept:.6f}")
print(f"Final loss: {loss(slope, intercept):.6f}")

# We want the minimum of LOSS, not the slope of the fitted line to be zero.
# A stationary point has zero loss gradients. For this quadratic bowl there
# is one global minimum and no saddle points. Three steps do not reach it.
# A learning rate that is too large can overshoot. Elsewhere, a stationary
# point can be a maximum or saddle; zero gradients alone do not prove a minimum.
