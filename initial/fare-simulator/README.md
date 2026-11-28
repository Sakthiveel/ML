# Fare training simulator

Run in WSL Ubuntu:

```bash
cd /home/shakthi/documents/ml/initial/fare-simulator
./play
```

Open http://localhost:8766. Stop the server with Ctrl+C. Use `./play --port 8767` for another port.

This uses the existing ML virtual environment at `../../.venv`. Its only Python dependency is Autograd (tested with 1.9.1). The plots are bundled locally; no internet connection is needed.

## Follow the five screens

1. **The question:** eight known trips, and a new distance to predict.
2. **Choose a rule:** three different lines all predict 50 at 2 km. See why that single point does not determine a line.
3. **Measure error:** inspect each prediction, error, squared error, and their average.
4. **Choose direction:** vary one parameter while holding the other fixed. Preview a small change before training.
5. **Train & replay:** take one update, watch automatic updates, or add a batch and scrub through its history.

The prediction graph has distance and fare axes. The two-parameter loss graph has base fare, price per km, and loss axes. Switch to **Price per km only** to fix the base at zero; its loss graph becomes a 2D curve. You can rotate the 3D plot or select the overhead contour view.

Edit starting guesses, then apply/reset. Sliders apply when released. Changing the query distance changes only the prediction to inspect, not the training data. Learning-rate changes apply to newly calculated updates; replay retains the learning rates originally used. Reset to compare runs from the same starting point.

## The small Python model

Read `model.py`. It contains the data, loss, Autograd derivatives, and training loop. `server.py` serves the page and calculates updates. The JavaScript draws plots and manages replay; it does not calculate training derivatives.

For each recorded trip:

    predicted fare = base fare + distance * price per km
    error = predicted fare - actual fare
    loss = sum of all eight squared errors / 8

Both derivatives are measured at the SAME old pair. Both new parameters are then calculated from that pair:

    new base = old base - learning rate * base derivative
    new rate = old rate - learning rate * rate derivative

The invented data are (distance, fare): (1,51), (2,59), (3,69), (4,81), (5,91), (6,99), (7,109), (8,121). Currency is illustrative rupees, not real taxi pricing.

At base=20, rate=5, loss=1938.5. Derivatives are -85 and -435. With learning rate=0.01 the first update gives base=20.85, rate=9.35, loss=490.52375.

The best two-parameter fit is base=40, rate=10, loss=1, predicting 105 at 6.5 km. The reference marker is calculated separately for comparison; gradient descent does not use the answer. In this linear least-squares example the loss is convex. That does not mean every machine-learning loss is convex.

Very large learning rates can diverge. The simulator stops before extremely large values. History is held in this browser tab, limited to 10,000 updates; export JSON before closing if you want to keep it. This is a learning simulator, not a production fare estimator.

## Check calculations

```bash
../../.venv/bin/python -m unittest -v test_model.py
```

Charts: Plotly.js 4.1.1, MIT licensed, bundled from https://cdn.plot.ly/plotly-4.1.1.min.js (license banner retained).
