"""
PRACTICE: Is an email spam?

QUESTION
For each email, you know:
    1. The number of promotional words, such as "free", "prize", or "winner".
    2. The number of links in the email.

Build logistic regression to estimate the probability that an email is spam.
Actual label: 1 = spam, 0 = not spam.

These are INVENTED teaching examples, not real collected emails.
The inputs are already small numbers; no preprocessing is required here.
Word and link counts do not determine the label perfectly. Some mistakes
are expected: a normal email can also contain promotional words or links.

DATA FORMAT
Each input row is [promotional_word_count, link_count].
training_inputs[index] matches actual_training_labels[index].
test_inputs[index] matches actual_test_labels[index].
There is no extra column of ones. Keep your base as a separate parameter.

YOUR TASKS
1. Choose initial float guesses for two weights and a base.
2. Calculate the score, then apply sigmoid to obtain a probability.
3. Calculate average log loss using the actual training labels.
4. Use gradient descent to update the two weights and the base.
5. Print the starting loss, training progress, and final loss.
6. With the learned parameters fixed, predict probabilities for the test emails.
7. Use a 0.5 cutoff to choose a label. Print each probability, predicted label,
   and actual label, then count how many test predictions were correct.

Use training data to learn. Keep test data out of parameter updates.
During training, calculate loss from probabilities, not thresholded labels.
The implementation below uses plain Python and explicit loss derivatives.

RUN IN WSL
    cd /home/shakthi/documents/ml
    uv sync
    uv run python exercises/logistic_regression/logistic_regression_practice.py
"""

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

print(f"Training emails: {len(training_inputs)}")
print(f"Test emails: {len(test_inputs)}")
print("Input order: promotional word count, link count")
print("Labels: 0 = not spam, 1 = spam")

from math import exp, log1p, isfinite

# Starting guesses for two weights and the base, not for the inputs.
w_1 = 0.4
w_2 = 0.8
base = 0.0
TRAINING_STEPS = 30
LEARNING_RATE = 0.03


def calculate_score(email_inputs, word_weight, link_weight, base):
    word_count, link_count = email_inputs
    return word_weight * word_count + link_weight * link_count + base


def sigmoid(score):
    # Both branches calculate 1 / (1 + exp(-score)).
    # This form also avoids overflow for very negative scores.
    if score >= 0:
        return 1.0 / (1.0 + exp(-score))
    exponential = exp(score)
    return exponential / (1.0 + exponential)


def predict_probability(email_inputs, word_weight, link_weight, base):
    score = calculate_score(email_inputs, word_weight, link_weight, base)
    return sigmoid(score)


def log_loss(score, actual_label):
    # This is the same log loss as:
    #   actual label 1: -log(sigmoid(score))
    #   actual label 0: -log(1 - sigmoid(score))
    # Written using the score to avoid log(0) when a probability rounds to 0 or 1.
    # log1p(value) means log(1 + value), computed accurately for small values.
    if score >= 0:
        return (1 - actual_label) * score + log1p(exp(-score))
    return -actual_label * score + log1p(exp(score))


def g(word_weight, link_weight, base):
    total_loss = 0.0
    for index in range(len(training_inputs)):
        score = calculate_score(training_inputs[index], word_weight, link_weight, base)
        actual_label = actual_training_labels[index]
        total_loss += log_loss(score, actual_label)
    return total_loss / len(training_inputs)


def calculate_gradients(word_weight, link_weight, base):
    word_gradient = 0.0
    link_gradient = 0.0
    base_gradient = 0.0

    for index in range(len(training_inputs)):
        word_count, link_count = training_inputs[index]
        probability = predict_probability(
            training_inputs[index], word_weight, link_weight, base
        )
        actual_label = actual_training_labels[index]

        # For sigmoid followed by log loss, the loss derivative with respect
        # to the SCORE simplifies to probability - actual_label.
        # Multiplying by the matching input gives the derivative for its weight.
        score_gradient = probability - actual_label
        word_gradient += score_gradient * word_count
        link_gradient += score_gradient * link_count
        base_gradient += score_gradient

    number_of_emails = len(training_inputs)
    return (
        word_gradient / number_of_emails,
        link_gradient / number_of_emails,
        base_gradient / number_of_emails,
    )


initial_loss = g(w_1, w_2, base)
print(f"\nStarting average log loss: {initial_loss:.6f}")

for step in range(1, TRAINING_STEPS + 1):
    # All three derivatives are calculated before changing any parameter.
    word_gradient, link_gradient, base_gradient = calculate_gradients(w_1, w_2, base)
    w_1 = w_1 - LEARNING_RATE * word_gradient
    w_2 = w_2 - LEARNING_RATE * link_gradient
    base = base - LEARNING_RATE * base_gradient

    if step == 1 or step % 10 == 0 or step == TRAINING_STEPS:
        current_loss = g(w_1, w_2, base)
        if not isfinite(current_loss):
            raise ValueError("Training became unstable; reduce the learning rate.")
        print(f"Step {step}: average log loss = {current_loss:.6f}")

print("\nLEARNED PARAMETERS")
print(f"Word weight: {w_1:.6f}")
print(f"Link weight: {w_2:.6f}")
print(f"Base: {base:.6f}")

# Test data is used only here, after training. The weights are no longer updated.
print("\nTEST EMAILS: 0 = not spam, 1 = spam")
correct_predictions = 0
for index in range(len(test_inputs)):
    probability = predict_probability(test_inputs[index], w_1, w_2, base)
    if probability >= 0.5:
        predicted_label = 1
    else:
        predicted_label = 0

    actual_label = actual_test_labels[index]
    if predicted_label == actual_label:
        correct_predictions += 1
    print(
        f"Inputs {test_inputs[index]} | Spam probability: {probability:.3f} | "
        f"Predicted label: {predicted_label} | Actual label: {actual_label}"
    )

print(f"Correct test predictions: {correct_predictions}/{len(test_inputs)}")
print(
    "This tiny invented dataset is a coding exercise, not evidence of a useful spam filter."
)
