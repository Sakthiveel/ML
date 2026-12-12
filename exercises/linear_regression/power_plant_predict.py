"""Use the saved model without training again.

Run with no arguments to print signed errors for the 10 largest distinct error magnitudes:
    uv run python exercises/linear_regression/power_plant_predict.py

Or supply your own four measurements in their ORIGINAL units:
    uv run python exercises/linear_regression/power_plant_predict.py --inputs 20 50 1013 60
Order: temperature (C), exhaust vacuum (cm Hg), pressure (millibar), humidity (%).
This example is an illustrative input, not a separately measured test record.
A prediction does not need an actual output. Calculating an error does.
"""

import argparse
from ml_playground.power_plant_data import load_raw_data
from ml_playground.power_plant_model import load_model, predict_power

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument(
    "--inputs",
    type=float,
    nargs=4,
    metavar=("TEMPERATURE", "VACUUM", "PRESSURE", "HUMIDITY"),
)
args = parser.parse_args()
model = load_model()

if args.inputs is not None:
    predicted_power = predict_power(args.inputs, model)[0]
    print(f"Predicted power output: {predicted_power:.2f} MW")
    print("No actual output supplied, so no prediction error can be calculated.")
else:
    raw_inputs, actual_power_outputs = load_raw_data()

    # The saved model tells us how many rows were used for training.
    number_of_training_records = model["training_records"]

    # First n rows were for training. Everything after those rows is for testing.
    test_inputs = raw_inputs[number_of_training_records:]
    test_actual_outputs = actual_power_outputs[number_of_training_records:]

    if len(test_inputs) == 0:
        raise ValueError("No records left for testing.")

    # Use the saved weights to predict power for every test row.
    predicted_outputs = predict_power(test_inputs, model)

    # Keep the original signed errors: positive means too high, negative too low.
    errors = []
    for index in range(len(predicted_outputs)):
        error = predicted_outputs[index] - test_actual_outputs[index]
        errors.append(float(error))

    # abs is used only to decide the order. It does not change the stored errors.
    errors.sort(key=abs, reverse=True)

    # Skip repeated magnitudes at two decimal places, keeping the largest first.
    seen_magnitudes = []
    highest_errors = []
    for error in errors:
        magnitude = round(abs(error), 2)
        if magnitude not in seen_magnitudes:
            seen_magnitudes.append(magnitude)
            highest_errors.append(error)
        if len(highest_errors) == 10:
            break

    print("Largest errors by magnitude (predicted minus actual):")
    for error in highest_errors:
        print(f"{error:+.2f} MW")
