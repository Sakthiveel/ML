# Each row: [number of promotional words, number of links].
training_inputs = [
    [0.0, 0.0],
    [1.0, 0.0],
    [0.0, 1.0],
    [1.0, 1.0],
    [2.0, 0.0],
    [0.0, 2.0],
    [2.0, 1.0],
    [1.0, 2.0],
    [3.0, 0.0],
    [0.0, 3.0],
    [3.0, 2.0],
    [2.0, 3.0],
    [4.0, 1.0],
    [1.0, 4.0],
    [3.0, 3.0],
    [4.0, 2.0],
    [2.0, 4.0],
    [5.0, 1.0],
    [1.0, 5.0],
    [4.0, 4.0],
]

# One label per input row, in exactly the same order.
actual_training_labels = [
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    1,
    0,
    0,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    0,
]

# Separate examples for checking predictions AFTER training.
test_inputs = [
    [2.0, 2.0],
    [5.0, 2.0],
    [3.0, 1.0],
    [2.0, 5.0],
    [1.0, 3.0],
    [4.0, 3.0],
    [4.0, 0.0],
    [3.0, 4.0],
]
actual_test_labels = [0, 1, 0, 1, 0, 1, 0, 1]

from math import isfinite
from autograd import grad

# Autograd-compatible scalar math; the data and loops remain plain Python.
from autograd.numpy import exp, log

# Keep your initial parameter guesses.
word_count_weight = 2.00
promotional_link_weight = 3.00
base = 3.00
TRAINING_STEPS = 3000
LEARNING_RATE = 0.03


def calculate_score(email_inputs, word_count_weight, promotional_link_weight, base):
    word_count, promotional_link_count = email_inputs
    return (
        word_count_weight * word_count
        + promotional_link_count * promotional_link_weight
        + base
    )


def sigmoid(score):
    # This is 1 / (1 + exp(-score)), written safely for negative scores too.
    if score >= 0:
        return 1.0 / (1.0 + exp(-score))
    exponential = exp(score)
    return exponential / (1.0 + exponential)


def calculate_log_loss(score, actual_label):
    spam_probability = sigmoid(score)
    # sigmoid(-score) equals 1 - spam_probability. Computing it this way
    # keeps tiny not-spam probabilities accurate when spam_probability is near 1.
    not_spam_probability = sigmoid(-score)

    # The LABEL chooses which outcome actually happened.
    if actual_label == 1:
        probability_of_actual_outcome = spam_probability
    else:
        probability_of_actual_outcome = not_spam_probability

    # Extreme wrong scores can make a tiny probability round to zero.
    # In that case the log loss is, to floating-point precision, abs(score).
    if probability_of_actual_outcome == 0.0:
        return abs(score)

    # High probability for the actual outcome -> small loss.
    # Low probability for the actual outcome -> large loss.
    return -log(probability_of_actual_outcome)


def g(word_count_weight, promotional_link_weight, base):
    total_loss = 0.0
    for index in range(len(training_inputs)):
        score = calculate_score(
            training_inputs[index], word_count_weight, promotional_link_weight, base
        )
        actual_label = actual_training_labels[index]
        total_loss += calculate_log_loss(score, actual_label)
    return total_loss / len(training_inputs)


# Differentiate the cost with respect to each of its three arguments.
word_weight_derivative = grad(g, 0)
link_weight_derivative = grad(g, 1)
base_derivative = grad(g, 2)

initial_loss = g(word_count_weight, promotional_link_weight, base)
print(f"Starting average log loss: {initial_loss:.6f}")

for step in range(1, TRAINING_STEPS + 1):
    # Calculate all three derivatives at the SAME current parameter values.
    word_gradient = word_weight_derivative(
        word_count_weight, promotional_link_weight, base
    )
    link_gradient = link_weight_derivative(
        word_count_weight, promotional_link_weight, base
    )
    base_gradient = base_derivative(word_count_weight, promotional_link_weight, base)

    word_count_weight = word_count_weight - LEARNING_RATE * word_gradient
    promotional_link_weight = promotional_link_weight - LEARNING_RATE * link_gradient
    base = base - LEARNING_RATE * base_gradient

    if step == 1 or step % 500 == 0 or step == TRAINING_STEPS:
        current_loss = g(word_count_weight, promotional_link_weight, base)
        if not isfinite(current_loss):
            raise ValueError("Training became unstable; reduce LEARNING_RATE.")
        print(f"Step {step}: average log loss = {current_loss:.6f}")

print("\nLEARNED PARAMETERS")
print(f"Word-count weight: {word_count_weight:.6f}")
print(f"Link-count weight: {promotional_link_weight:.6f}")
print(f"Base: {base:.6f}")

# Testing only: use the learned parameters without changing them.
print("\nTEST EMAILS: 1 = spam, 0 = not spam")
correct_predictions = 0
for index in range(len(test_inputs)):
    score = calculate_score(
        test_inputs[index], word_count_weight, promotional_link_weight, base
    )
    spam_probability = sigmoid(score)

    # The cutoff is used AFTER training, never inside the training loss.
    if spam_probability >= 0.5:
        predicted_label = 1
    else:
        predicted_label = 0

    actual_label = actual_test_labels[index]
    if predicted_label == actual_label:
        correct_predictions += 1

    print(
        f"Inputs: {test_inputs[index]} | Score: {score:.3f} | "
        f"Spam probability: {spam_probability:.3f} | "
        f"Predicted label: {predicted_label} | Actual label: {actual_label}"
    )

print(f"Correct test predictions: {correct_predictions}/{len(test_inputs)}")
print("These are invented teaching examples, not a real-world spam-filter evaluation.")
