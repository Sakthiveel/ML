"""Data setup for power_plant_regression.py. No regression algorithm here.

Source: https://doi.org/10.24432/C5002N
Pinar Tufekci and Heysem Kaya, UCI (2014), CC BY 4.0.
The original ZIP is read without modification.
"""

from io import BytesIO
from zipfile import ZipFile

import numpy as np
import pandas as pd

from ml_playground.paths import PROJECT_ROOT


def load_raw_data():
    """Read measurements in their original units and actual power outputs."""
    zip_path = PROJECT_ROOT / "data" / "power-plant" / "combined-cycle-power-plant.zip"
    with ZipFile(zip_path) as archive:
        workbook = archive.read("CCPP/Folds5x2_pp.xlsx")
    # Other worksheets contain shuffled copies of these same records.
    data = pd.read_excel(BytesIO(workbook), sheet_name=0, engine="openpyxl")
    features = ["AT", "V", "AP", "RH"]
    if list(data.columns) != features + ["PE"]:
        raise ValueError(f"Unexpected columns: {list(data.columns)}")
    values = data.to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Data contains missing or nonfinite values.")

    raw_inputs = data[features].to_numpy(dtype=float)
    actual_power_outputs = data["PE"].to_numpy(dtype=float)
    return raw_inputs, actual_power_outputs


def load_training_data(number_of_records):
    """Prepare only the first requested records; keep the others out of training."""
    raw_inputs, actual_power_outputs = load_raw_data()
    if not 1 < number_of_records < len(raw_inputs):
        raise ValueError(
            "Choose at least 2 training records and leave some for testing."
        )
    training_inputs = raw_inputs[:number_of_records]
    means = training_inputs.mean(axis=0)
    scales = training_inputs.std(axis=0)
    if np.any(scales == 0):
        raise ValueError("An input column has no variation.")
    inputs = (training_inputs - means) / scales
    # Save these settings so future inputs get exactly the same preparation.
    preparation = {"means": means.tolist(), "scales": scales.tolist()}
    return inputs, actual_power_outputs[:number_of_records], preparation
