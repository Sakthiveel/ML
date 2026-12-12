"""The same small taxi model as taxi-fare-simple.py; Autograd computes derivatives."""

import math
from autograd import grad

TRIPS = [
    (1.0, 51.0),
    (2.0, 59.0),
    (3.0, 69.0),
    (4.0, 81.0),
    (5.0, 91.0),
    (6.0, 99.0),
    (7.0, 109.0),
    (8.0, 121.0),
]


def loss(base_fare, price_per_km):
    total = 0.0
    for distance, actual_fare in TRIPS:
        prediction = base_fare + distance * price_per_km
        total += (prediction - actual_fare) ** 2
    return total / len(TRIPS)


base_derivative = grad(loss, 0)
rate_derivative = grad(loss, 1)


def snapshot(base, rate):
    return {
        "base": float(base),
        "rate": float(rate),
        "loss": float(loss(base, rate)),
        "base_gradient": float(base_derivative(base, rate)),
        "rate_gradient": float(rate_derivative(base, rate)),
        "predictions": [float(base + distance * rate) for distance, _ in TRIPS],
        "learning_rate_used": None,
    }


def reference_fit(mode):
    """Display-only least-squares reference. Training never calls this function."""
    if mode == "one":
        base = 0.0
        rate = sum(x * y for x, y in TRIPS) / sum(x * x for x, _ in TRIPS)
    else:
        mean_x = sum(x for x, _ in TRIPS) / len(TRIPS)
        mean_y = sum(y for _, y in TRIPS) / len(TRIPS)
        rate = sum((x - mean_x) * (y - mean_y) for x, y in TRIPS) / sum(
            (x - mean_x) ** 2 for x, _ in TRIPS
        )
        base = mean_y - mean_x * rate
    return {"base": base, "rate": rate, "loss": float(loss(base, rate))}


def simulate(payload):
    if not isinstance(payload, dict):
        raise ValueError("Send a JSON object.")
    mode = payload.get("mode", "two")
    if mode not in ("one", "two"):
        raise ValueError("Choose one or two adjustable parameters.")
    try:
        base = float(payload.get("base", 20))
        rate = float(payload.get("rate", 5))
        learning_rate = float(payload.get("learning_rate", 0.01))
    except ValueError, TypeError:
        raise ValueError("Enter numbers for the starting guesses and learning rate.")
    if not all(math.isfinite(value) for value in (base, rate, learning_rate)):
        raise ValueError("All values must be finite numbers.")
    if abs(base) > 100000 or abs(rate) > 100000:
        raise ValueError("Parameters are too large. Reset to smaller starting guesses.")
    if not 0 < learning_rate <= 1:
        raise ValueError("Learning rate must be greater than 0 and at most 1.")
    steps = payload.get("steps", 0)
    if type(steps) is not int or not 0 <= steps <= 3000:
        raise ValueError("Request between 0 and 3000 updates.")
    if mode == "one":
        base = 0.0  # This alternate model fixes the intercept; it does not train it.
    current = snapshot(base, rate)
    states = [current]
    stopped = None
    for _ in range(steps):
        # Both derivatives come from the SAME old pair of parameters.
        next_base = (
            base - learning_rate * current["base_gradient"] if mode == "two" else 0.0
        )
        next_rate = rate - learning_rate * current["rate_gradient"]
        if (
            not all(math.isfinite(v) for v in (next_base, next_rate))
            or max(abs(next_base), abs(next_rate)) > 100000
            or loss(next_base, next_rate) > 1e10
        ):
            stopped = "Loss is exploding. Training paused before the next update. Lower the learning rate and reset."
            break
        base, rate = next_base, next_rate
        current = snapshot(base, rate)
        current["learning_rate_used"] = learning_rate
        states.append(current)
    return {"states": states, "stopped": stopped}
