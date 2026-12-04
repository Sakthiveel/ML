"""Save and reuse the weights learned in power-plant-regression.py."""

import json
from pathlib import Path
import numpy as np

MODEL_PATH = Path(__file__).resolve().parent / 'models' / 'power-plant.json'


def save_model(weights, base, preparation, training_records):
    model = {
        'feature_order': ['temperature', 'exhaust_vacuum', 'air_pressure', 'humidity'],
        'input_units': ['degrees Celsius', 'cm Hg', 'millibar', 'percent'],
        'output_unit': 'MW',
        'weights': [float(weight) for weight in weights],
        'base': float(base),
        'preparation': preparation,
        'training_records': int(training_records),
        'training_selection': 'first rows of the first worksheet',
        'dataset_source': 'https://doi.org/10.24432/C5002N',
    }
    MODEL_PATH.parent.mkdir(exist_ok=True)
    MODEL_PATH.write_text(json.dumps(model, indent=2) + '\n', encoding='utf-8')
    return MODEL_PATH


def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError('Run power-plant-regression.py first to save a model.')
    return json.loads(MODEL_PATH.read_text(encoding='utf-8'))


def predict_power(raw_inputs, model):
    """Predict MW from original measurements; no actual answers are needed."""
    measurements = np.asarray(raw_inputs, dtype=float)
    if measurements.ndim == 1:
        measurements = measurements.reshape(1, -1)
    if measurements.ndim != 2 or measurements.shape[1] != 4:
        raise ValueError('Supply four measurements per observation.')
    if not np.isfinite(measurements).all():
        raise ValueError('Measurements must be finite numbers.')
    means = np.array(model['preparation']['means'])
    scales = np.array(model['preparation']['scales'])
    prepared_inputs = (measurements - means) / scales
    return prepared_inputs @ np.array(model['weights']) + model['base']
