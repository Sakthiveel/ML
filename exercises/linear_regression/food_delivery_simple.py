from autograd import grad

# Each pair is (parcel weight in kg, delivery cost in rupees).
deliveries = [
    (1.0, 74.0),  # (Weight in Kg, Delivery Cost)
    (2.0, 91.0),
    (3.0, 116.0),
    (4.0, 128.0),
    (5.0, 153.0),
    (6.0, 169.0),
    (7.0, 192.0),
    (8.0, 207.0),
]

# Build a model to predict a parcel’s delivery cost from its weight.

# The delivery company charges a fixed handling fee plus an amount per kilogram.
# You don’t know either amount—you only have these past deliveries.

# Your task:
# 1. Choose initial guesses for handling_fee and price_per_kg.
# 2. Define the loss as the average squared error across all eight deliveries.
# 3. Use gradient descent to adjust both guesses. You can use Autograd for the derivatives.
# 4. Print the parameter values and loss during training.
# 5. Use the learned rule to predict the delivery cost for a 4.5 kg parcel.
# The weights and recorded costs stay fixed. Only the two parameters change during training.

# These are invented teaching records. They don’t lie perfectly on one line, so don’t expect zero loss.

TRAINING_LOOP = 10
LEARNING_RATE = 0.5
### Initial Guess

base_fee = 60
price_per_kg = 55.0


###


def g(base_fee, price_per_kg):
    sum_of_sqaured_erros = 0.0
    for [weight_in_kg, actual_delivery_cost] in deliveries:
        predicted_delivery_cost = base_fee + weight_in_kg * price_per_kg
        error = predicted_delivery_cost - actual_delivery_cost
        sum_of_sqaured_erros += error**2
    return sum_of_sqaured_erros / len(deliveries)


first_gradient = grad(g)
second_gradient = grad(first_gradient)

print("Initial Price per kg: ", price_per_kg)

for step in range(1, TRAINING_LOOP + 1):
    first_derivative_at_price = first_gradient(price_per_kg)
    second_derivative_at_price = second_gradient(price_per_kg)

    if second_derivative_at_price == 0:
        raise Exception("Zero can't be divided")

    new_price = price_per_kg - LEARNING_RATE * (
        first_derivative_at_price / second_derivative_at_price
    )

    print("First Derivative at price = ", first_derivative_at_price)
    print("Second derivative at price = ", second_derivative_at_price)
    print("New Price = ", new_price)

    price_per_kg = new_price


print("Price for 6.5Kg item delivery cost is ", price_per_kg * 6.5)
