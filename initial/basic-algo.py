from autograd import grad

def gradient_descent(g, alpha, max_its, w):
    # Create a function that computes the derivative / gradient of g
    gradient = grad(g)

    # Store the starting weight and its cost
    weight_history = [w]
    cost_history = [g(w)]

    # Gradient descent loop
    for k in range(max_its):
        # Evaluate the gradient at the current weight
        grad_eval = gradient(w)

        # Move downhill
        w = w - alpha * grad_eval

        # Save the updated weight and cost
        weight_history.append(w)
        cost_history.append(g(w))

    return weight_history, cost_history

def g(w):
    return (w - 3)**2


weight_history, cost_history = gradient_descent(
    g=g,
    alpha=0.1,
    max_its=20,
    w=10.0
)

print(weight_history[-1])
print(cost_history[-1])