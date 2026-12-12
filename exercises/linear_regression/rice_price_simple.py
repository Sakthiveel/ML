# In WSL:
# uv sync
# uv run python exercises/linear_regression/rice_price_simple.py

from autograd import grad

# A pretend rice shop. These are example bills, not live market prices.
# Each pair is (kilograms bought, actual amount paid in rupees).
# Small purchases, bulk purchases, and two different bills for the same quantity.
# The amounts vary slightly: one price per kg cannot match every bill exactly.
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


# This replaces g(w) = (w - 3)**2 from your basic_algo.py.
# Give it ONE guessed price. It returns how badly that guess fits the bills.
def g(price_per_kg):
    sum_of_squared_errors = 0.0
    for kilograms, actual_bill in bills:
        predicted_bill = kilograms * price_per_kg
        error = predicted_bill - actual_bill
        sum_of_squared_errors += error**2
    return sum_of_squared_errors / len(bills)


# Same library call as your original program: the derivative of g.
gradient = grad(g)

price_per_kg = 10.0  # Our starting guess. This is your original w.
# Larger quantities make this loss curve steeper. Use a smaller step size.
learning_rate = 0.01  # Your original alpha.
training_steps = 200  # Change to 1 to watch just one update.

print("RICE SHOP: find the price per kilogram from these bills")
for kilograms, actual_bill in bills:
    print(f"  {kilograms:g} kg cost Rs {actual_bill:.2f}")

for step in range(1, training_steps + 1):
    print(f"\nSTEP {step}: current guess = Rs {price_per_kg:.4f} per kg")

    # Show what this guessed price predicts for each known bill.
    for kilograms, actual_bill in bills:
        predicted_bill = kilograms * price_per_kg
        error = predicted_bill - actual_bill
        print(
            f"  {kilograms:g} kg: predicted Rs {predicted_bill:.4f}, "
            f"actual Rs {actual_bill:.2f}, error {error:+.4f}"
        )

    current_loss = g(price_per_kg)
    derivative_at_current_price = gradient(price_per_kg)

    # Exactly your rule: w_new = w_old - alpha * gradient(w_old).
    new_price = price_per_kg - learning_rate * derivative_at_current_price

    print(f"  Loss = {current_loss:.6f} (average squared bill error)")
    print(f"  Derivative at this price = {derivative_at_current_price:.6f}")
    print(
        f"  New price = {price_per_kg:.4f} - {learning_rate} * "
        f"({derivative_at_current_price:.6f}) = {new_price:.4f}"
    )
    print(f"  Loss after this update = {g(new_price):.6f}")

    price_per_kg = new_price
    # Repeat using the new price. The bills stay unchanged.

print(f"\nAfter {training_steps} updates: Rs {price_per_kg:.4f} per kg")
print(f"Final loss: {g(price_per_kg):.6f}")

# Only price_per_kg is adjusted. No intercept, packing fee, or second parameter.
# On a graph: horizontal axis = guessed price; vertical axis = g(guessed price).
# Training seeks the price that best fits ALL these bills under squared error.
# Their variation means even the best price will have a nonzero loss.
# We never assign the best price directly.
