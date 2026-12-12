# In WSL:
# uv sync
# uv run python exercises/linear_regression/taxi_fare_simple.py

from autograd import grad

# Invented teaching data: (trip distance in km, fare actually paid in rupees).
trips = [
    (1.0, 51.0),
    (2.0, 59.0),
    (3.0, 69.0),
    (4.0, 81.0),
    (5.0, 91.0),
    (6.0, 99.0),
    (7.0, 109.0),
    (8.0, 121.0),
]


# Same idea as the rice example, now with TWO adjustable numbers.
# Book equation (5.3): predicted fare = w0 + distance * w1.
# Here base_fare is w0 (intercept); price_per_km is w1 (slope).
# Distance is still the only input feature.
def g(base_fare, price_per_km):
    sum_of_squared_errors = 0.0
    for distance_km, actual_fare in trips:
        predicted_fare = base_fare + distance_km * price_per_km
        error = predicted_fare - actual_fare
        sum_of_squared_errors += error**2
    return sum_of_squared_errors / len(trips)


# Ask Autograd for derivatives of the LOSS with respect to each parameter.
# Argument 0 of g is base_fare; argument 1 is price_per_km.
base_fare_derivative = grad(g, 0)
price_per_km_derivative = grad(g, 1)

# Starting guesses, NOT the correct answers. Training replaces these numbers.
base_fare = 20.0
price_per_km = 5.0
learning_rate = 0.01
training_steps = 3000  # Set to 1 to inspect just the first update.

print("TAXI FARES: estimate a starting charge and a price per kilometre")
print(f"Starting guesses: Rs {base_fare:.2f} starting charge, Rs {price_per_km:.2f}/km")
print(f"Starting loss: {g(base_fare, price_per_km):.6f}")

for step in range(1, training_steps + 1):
    # Evaluate BOTH derivatives at the same current pair of guesses.
    base_fare_gradient = base_fare_derivative(base_fare, price_per_km)
    price_per_km_gradient = price_per_km_derivative(
        base_fare, price_per_km
    )  ## Could be just also taken into consideration all their second order derivative too.

    # Your familiar rule, once for each adjustable number:
    # new value = old value - learning_rate * loss derivative.
    new_base_fare = base_fare - learning_rate * base_fare_gradient
    new_price_per_km = price_per_km - learning_rate * price_per_km_gradient

    # Show the first three updates and later checkpoints to keep output short.
    if step <= 3 or step % 500 == 0 or step == training_steps:
        print(f"\nSTEP {step}")
        print(
            f"  Starting charge: {base_fare:.6f} - {learning_rate} * "
            f"({base_fare_gradient:.6f}) = {new_base_fare:.6f}"
        )
        print(
            f"  Price per km:    {price_per_km:.6f} - {learning_rate} * "
            f"({price_per_km_gradient:.6f}) = {new_price_per_km:.6f}"
        )
        print(
            f"  Loss: {g(base_fare, price_per_km):.6f} -> "
            f"{g(new_base_fare, new_price_per_km):.6f}"
        )

    base_fare = new_base_fare
    price_per_km = new_price_per_km

print("\nLEARNED RULE")
print(f"fare = {base_fare:.6f} + distance_km * {price_per_km:.6f}")
print(f"Final loss: {g(base_fare, price_per_km):.6f}")

print("\nCompare predictions with the eight recorded fares:")
for distance_km, actual_fare in trips:
    predicted_fare = base_fare + distance_km * price_per_km
    print(
        f"  {distance_km:g} km: predicted Rs {predicted_fare:.2f}, "
        f"actual Rs {actual_fare:.2f}, error {predicted_fare - actual_fare:+.2f}"
    )

# Make a prediction for a distance not present in the training records.
# This uses the learned values. It does not perform another training update.
new_trip_distance = 6.5
predicted_fare = base_fare + new_trip_distance * price_per_km
print(f"\nPredicted fare for {new_trip_distance} km: Rs {predicted_fare:.2f}")

# Check your result: this dataset's least-squares solution is base_fare=40,
# price_per_km=10, with mean squared error=1. We never assign those values above.
# The recorded fares vary, so the best-fitting line still has nonzero loss.
