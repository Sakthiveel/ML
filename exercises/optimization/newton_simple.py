# In WSL:
# uv sync
# uv run python exercises/optimization/newton_simple.py

from autograd import grad

# Each pair is (input, correct answer).
examples = [(1.0, 2.2), (2.0, 3.8), (3.0, 6.1), (4.0, 7.9), (5.0, 10.2)]


def loss(slope, intercept):
    sum_of_squared_errors = 0.0
    for input_value, correct_answer in examples:
        predicted_answer = slope * input_value + intercept
        error = predicted_answer - correct_answer
        sum_of_squared_errors += error**2
    return sum_of_squared_errors / len(examples)


# Same first derivatives as gradient descent.
# 0 means differentiate with respect to slope; 1 means intercept.
slope_derivative = grad(loss, 0)
intercept_derivative = grad(loss, 1)

# Differentiate those derivative functions again to get second derivatives.
slope_second_derivative = grad(slope_derivative, 0)
intercept_second_derivative = grad(intercept_derivative, 1)
mixed_second_derivative = grad(slope_derivative, 1)

slope = 2.0
intercept = 3.0
print(
    f"Before update: slope={slope:.6f}, intercept={intercept:.6f}, loss={loss(slope, intercept):.6f}"
)

# Ask the library for all derivative values at the CURRENT location.
slope_gradient = slope_derivative(slope, intercept)
intercept_gradient = intercept_derivative(slope, intercept)
slope_curvature = slope_second_derivative(slope, intercept)
intercept_curvature = intercept_second_derivative(slope, intercept)
mixed_curvature = mixed_second_derivative(slope, intercept)

print(
    f"First derivatives: slope={slope_gradient:.6f}, intercept={intercept_gradient:.6f}"
)
print("Second derivatives (the Hessian):")
print(f"  [{slope_curvature:.6f}, {mixed_curvature:.6f}]")
print(f"  [{mixed_curvature:.6f}, {intercept_curvature:.6f}]")

# Newton for ONE parameter: W_new = W_old - first_derivative / second_derivative.
# Here there are TWO parameters. They affect each other's gradients, so the
# mixed derivative matters too. We solve these two equations together:
#
# slope_curvature * slope_adjustment
#     + mixed_curvature * intercept_adjustment = slope_gradient
# mixed_curvature * slope_adjustment
#     + intercept_curvature * intercept_adjustment = intercept_gradient
#
# Why? The new gradient is approximately old_gradient - Hessian * adjustment.
# We choose the adjustment that makes that estimate zero.
# The formulas below are the explicit solution of those two equations.
determinant = slope_curvature * intercept_curvature - mixed_curvature**2
if abs(determinant) < 1e-12:
    raise ValueError(
        "Cannot solve this update: the Hessian is singular or nearly singular."
    )

slope_adjustment = (
    intercept_curvature * slope_gradient - mixed_curvature * intercept_gradient
) / determinant
intercept_adjustment = (
    slope_curvature * intercept_gradient - mixed_curvature * slope_gradient
) / determinant

# Take one full Newton step. Curvature determines the adjustment size.
new_slope = slope - slope_adjustment
new_intercept = intercept - intercept_adjustment

print("\nOne Newton update:")
print(f"  slope:     {slope:.6f} - ({slope_adjustment:.6f}) = {new_slope:.6f}")
print(
    f"  intercept: {intercept:.6f} - ({intercept_adjustment:.6f}) = {new_intercept:.6f}"
)
slope = new_slope
intercept = new_intercept

print(f"\nFinal rule: answer = {slope:.6f} * input + {intercept:.6f}")
print(f"Final loss: {loss(slope, intercept):.6f}")
print(f"Final slope derivative:     {slope_derivative(slope, intercept):.12f}")
print(f"Final intercept derivative: {intercept_derivative(slope, intercept):.12f}")

# This particular quadratic loss reaches its minimum in one Newton update:
# slope ~= 2.01, intercept ~= 0.01, loss ~= 0.0262, both gradients ~= 0.
# Its gradient changes linearly, so the estimate used above is exact here.
# The Hessian is positive definite (slope_curvature > 0, determinant > 0),
# which makes this stationary point the unique global minimum.
# The nonzero loss means one line cannot perfectly fit all the examples.
# On other losses, Newton may need repeated/damped steps, approach a saddle
# or maximum, or fail to converge. It is not an automatic cure for saddles.
