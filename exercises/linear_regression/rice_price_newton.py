# In WSL:
# uv sync
# uv run python exercises/linear_regression/rice_price_newton.py

from autograd import grad

# Same 15 example bills as rice_price_simple.py.
# Each pair is (kilograms bought, amount paid in rupees).
bills = [
    (0.25, 8.00),
    (0.50, 14.50),
    (0.75, 23.00),
    (1.00, 29.00),
    (1.00, 31.00),
    (1.50, 44.00),
    (2.00, 61.00),
    (2.50, 74.00),
    (3.00, 92.00),
    (4.00, 118.00),
    (5.00, 153.00),
    (6.00, 177.00),
    (8.00, 244.00),
    (10.00, 296.00),
    (12.00, 365.00),
]


# The SAME loss function: a guessed price goes in, average squared error comes out.
def g(price_per_kg):
    sum_of_squared_errors = 0.0
    for kilograms, actual_bill in bills:
        predicted_bill = kilograms * price_per_kg
        error = predicted_bill - actual_bill
        sum_of_squared_errors += error**2
    return sum_of_squared_errors / len(bills)


# Autograd handles both derivatives. No manual differentiation.
first_derivative = grad(g)
second_derivative = grad(first_derivative)  # Differentiate the derivative again.

price_per_kg = 10.0
training_steps = 1  # One full Newton step is enough for THIS quadratic loss.

print("RICE SHOP: Newton's method, adjusting only price per kilogram")
print(f"Starting price: Rs {price_per_kg:.6f} per kg")
print(f"Starting loss: {g(price_per_kg):.6f}")

for step in range(1, training_steps + 1):
    # Evaluate both derivatives at the SAME current guessed price.
    first_derivative_at_price = first_derivative(price_per_kg)
    second_derivative_at_price = second_derivative(price_per_kg)

    # Newton divides by the second derivative, so it must not be zero.
    if abs(second_derivative_at_price) < 1e-12:
        raise ValueError("Second derivative is too close to zero for this update.")

    # Previously: new_price = price - learning_rate * first_derivative.
    # Now:        new_price = price - first_derivative / second_derivative.
    # This is a full Newton step. Curvature determines the adjustment size.
    new_price = price_per_kg - first_derivative_at_price / second_derivative_at_price

    print(f"\nSTEP {step}")
    print(f"  First derivative:  {first_derivative_at_price:.6f}")
    print(f"  Second derivative: {second_derivative_at_price:.6f}")
    print(
        f"  New price = {price_per_kg:.6f} - ({first_derivative_at_price:.6f}) "
        f"/ {second_derivative_at_price:.6f} = {new_price:.6f}"
    )
    print(f"  Loss: {g(price_per_kg):.6f} -> {g(new_price):.6f}")

    price_per_kg = new_price

print(f"\nAfter {training_steps} update(s): Rs {price_per_kg:.6f} per kg")
print(f"Final loss: {g(price_per_kg):.6f}")
print(f"First derivative at the final price: {first_derivative(price_per_kg):.12f}")

print("\nCheck the predicted bills using the updated price:")
for kilograms, actual_bill in bills:
    predicted_bill = kilograms * price_per_kg
    print(
        f"  {kilograms:g} kg: predicted Rs {predicted_bill:.2f}, actual Rs {actual_bill:.2f}"
    )

# Only ONE adjustable number: price_per_kg. No packing fee or intercept.
# For this upward-opening quadratic bowl, Newton reaches the minimum in one
# update (apart from rounding). The first derivative there is approximately zero.
# The loss remains above zero because the bills don't agree on one exact price.
# This one-step result is specific to a quadratic. For other functions Newton
# may need repeated or smaller steps, and can fail or reach a maximum/saddle.
