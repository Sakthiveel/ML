# -*- coding: utf-8 -*-
"""
=============================================================================
  NEWTON'S METHOD  -  A Second-Order Optimization Algorithm
=============================================================================

WHAT IS THIS SCRIPT?
--------------------
This script finds the *minimum* of a mathematical function (called the "cost
function") using Newton's Method - a classic optimization algorithm used
widely in Machine Learning, deep learning, and scientific computing.

REAL-WORLD ANALOGY:
-------------------
Imagine you are blindfolded on a hilly landscape and want to reach the
lowest valley. Two ways to navigate:
  * Gradient Descent  -> feels the *slope* (first derivative) and takes a
                         small step downhill each time.  Slow but simple.
  * Newton's Method   -> feels the *slope* AND the *curvature* (how sharply
                         the hill bends) and leaps to the bottom in far
                         fewer steps!

KEY MATH CONCEPTS:
------------------
  * Gradient  - a vector that points in the direction of steepest *increase*.
                We move OPPOSITE to it to go downhill.
                Example: gradient of f(x) = x^2 at x=3  ->  f'(x) = 2x = 6
  * Hessian   - a matrix of second derivatives that describes *curvature*.
                Think of it as "how bent is the landscape here?"
  * Update rule:  w_new = w_old - H_inverse * grad_g(w_old)
                  (move by the gradient divided by the curvature)
=============================================================================
"""

# -----------------------------------------------------------------------------
# SECTION 1: IMPORTS
# -----------------------------------------------------------------------------

# WHY autograd.numpy INSTEAD of plain numpy?
# ------------------------------------------
# `autograd` is a library that can AUTOMATICALLY compute derivatives
# (gradients, hessians) of any function you write.  You do NOT have to
# derive the formulas by hand!
#
# Plain numpy:    import numpy as np         # no auto-differentiation
# Autograd wrap:  import autograd.numpy as np # same API but now "watchable"
#
# SAMPLE:
#   import numpy as np
#   x = np.array([3.0])
#   # numpy has no idea what the derivative of x**2 is at runtime
#
#   import autograd.numpy as np
#   from autograd import grad
#   f = lambda x: x[0]**2
#   df = grad(f)
#   print(df(np.array([3.0])))   # -> [6.0]  (computed automatically!)
import autograd.numpy as np

# `grad(f)` returns a NEW FUNCTION that computes the gradient vector.
# Think of it like:   if f is a recipe, grad gives you the *rate-of-change*
# recipe automatically.
#
# SAMPLE:
#   from autograd import grad
#   f = lambda w: w[0]**2 + w[1]**2      # f(x,y) = x^2 + y^2
#   gradient_f = grad(f)                  # a new function: (x,y) -> (2x, 2y)
#   print(gradient_f(np.array([3.0, 4.0])))  # -> [6. 8.]
from autograd import grad

# `hessian(f)` returns a NEW FUNCTION that computes the Hessian matrix H.
# The Hessian is a square matrix of all second partial derivatives.
# For f(x,y): H = [[d2f/dx2,   d2f/dxdy],
#                  [d2f/dydx,  d2f/dy2 ]]
#
# SAMPLE:
#   from autograd import hessian
#   f = lambda w: w[0]**2 + w[1]**2
#   H_f = hessian(f)
#   H = H_f(np.array([3.0, 4.0]))
#   print(H)   # -> [[2. 0.]   (constant for a quadratic)
#              #    [0. 2.]]
from autograd import hessian


# -----------------------------------------------------------------------------
# SECTION 2: NEWTON'S METHOD FUNCTION
# -----------------------------------------------------------------------------


def newtons_method(g, max_its, w, **kwargs):
    """
    Minimize a function g using Newton's Method.

    PARAMETERS
    ----------
    g        : function  - the cost function to minimize.
                           Must accept a numpy array w and return a scalar.
                           Example:  g = lambda w: w[0]**2 + w[1]**2
    max_its  : int       - how many Newton steps to take (iterations).
                           Example:  max_its = 10
    w        : np.array  - starting guess for the parameters.
                           Example:  w = np.array([3.0, 3.0])
    **kwargs             - optional keyword arguments, e.g. epsilon=1e-5

    RETURNS
    -------
    weight_history : list of np.array  - w values at each step
    cost_history   : list of float     - g(w) values at each step

    EXAMPLE CALL:
        w_hist, c_hist = newtons_method(my_func, max_its=10,
                                        w=np.array([3.0, 3.0]))
    """

    # -- 2a. Build the automatic gradient function ---------------------------
    #
    # `grad(g)` creates a callable that, when called with a weight vector w,
    # returns the gradient of g(w) - a vector of partial derivatives.
    #
    # WHY: We need to know "which direction is uphill?" at every step.
    #
    # SAMPLE:
    #   g        = lambda w: w[0]**2 + 2*w[1]**2
    #   gradient = grad(g)
    #   print(gradient(np.array([1.0, 2.0])))  # -> [2.0, 8.0]
    #                                           #   (dg/dx=2x, dg/dy=4y)
    gradient = grad(g)

    # -- 2b. Build the automatic Hessian function ----------------------------
    #
    # `hessian(g)` creates a callable returning a matrix of second partial
    # derivatives.
    #
    # WHY: The Hessian tells us the *curvature* of g at w. Combined with
    # the gradient, it lets us jump more accurately to the minimum.
    #
    # SAMPLE:
    #   hess = hessian(g)
    #   H = hess(np.array([1.0, 2.0]))
    #   # For g = x^2 + 2y^2: H = [[2, 0], [0, 4]]
    hess = hessian(g)

    # (DEBUG PRINT - you can remove this once you understand the shapes)
    print(gradient, hess, "This is all")

    # -- 2c. Numerical stability / regularization parameter (epsilon) --------
    #
    # PROBLEM:  Newton's update requires solving  A*w_new = b, where A is
    # the Hessian.  If the Hessian is *nearly singular* (ill-conditioned),
    # `np.linalg.solve` might blow up or give garbage results.
    #
    # FIX:  Add a tiny number (epsilon) to each diagonal of the Hessian:
    #       A = H + epsilon * I
    # This is called "Tikhonov regularization" or "damping".
    # It nudges the Hessian away from singularity without changing the
    # answer much (because epsilon is tiny: 10^-7).
    #
    # SAMPLE (why it matters):
    #   H_singular = np.array([[1.0, 1.0], [1.0, 1.0]])  # singular!
    #   # np.linalg.solve(H_singular, b)  -> LinAlgError!
    #   eps = 1e-7
    #   H_safe = H_singular + eps * np.eye(2)             # now invertible
    epsilon = 10 ** (-7)  # default: very small to minimally distort H

    # Allow the caller to override epsilon via keyword argument.
    # SAMPLE:
    #   newtons_method(g, 10, w, epsilon=1e-4)  # uses 1e-4 instead of 1e-7
    if "epsilon" in kwargs:
        epsilon = kwargs["epsilon"]

    # -- 2d. History containers -----------------------------------------------
    #
    # We record EVERY weight vector and EVERY cost value so we can:
    #   * Plot the convergence curve later
    #   * Inspect how quickly the algorithm approached the minimum
    #
    # We seed them with the STARTING values (step 0, before any updates).
    #
    # SAMPLE:
    #   w = np.array([3.0, 3.0])
    #   weight_history = [w]          # -> [array([3., 3.])]
    #   cost_history   = [g(w)]       # -> [e.g., 36.0 for x^2+2y^2+xy at (3,3)]
    weight_history = [w]
    cost_history = [g(w)]

    # -- 2e. Main Newton iteration loop ---------------------------------------
    #
    # Each iteration performs ONE Newton step:
    #   1. Compute gradient grad(g)(w)    -> "which way is uphill?"
    #   2. Compute Hessian H(w)           -> "how curved is the surface?"
    #   3. Solve (H + eps*I)*w_new = (H + eps*I)*w - grad(g)(w)
    #      which is equivalent to:  w_new = w - H_inverse * grad(g)(w)
    #   4. Store results
    #
    # SAMPLE (manually doing 1 Newton step for g=x^2):
    #   w=3.0, g'(3)=6, g''(3)=2
    #   w_new = 3 - (1/2)*6 = 0  <- arrives at minimum in ONE step!
    for k in range(max_its):
        # k = 0, 1, 2, ... max_its-1

        # Step 1: Evaluate gradient at current w
        # grad_eval is a numpy array, e.g. [6.0, 12.0] meaning:
        #   "at current (x,y), f increases 6 units per unit x,
        #    and 12 units per unit y"
        grad_eval = gradient(w)

        # Step 2: Evaluate Hessian at current w
        # hess_eval comes out as a higher-dimensional tensor from autograd.
        # We MUST reshape it to a 2D matrix.
        hess_eval = hess(w)

        # -- 2f. Reshape Hessian tensor -> square matrix ----------------------
        #
        # autograd returns hessian as a 4D array for a 2-variable function.
        # We need a 2D (N x N) matrix for linear algebra operations.
        #
        # HOW IT WORKS:
        #   np.size(hess_eval) -> total number of elements, e.g. 4 for 2-var
        #   sqrt(4) = 2        -> side length of the square matrix
        #   np.reshape(...)    -> rearranges elements into shape (2, 2)
        #
        # SAMPLE:
        #   arr = np.array([[[[2, 0], [0, 0]], [[0, 0], [0, 4]]]])
        #   n   = int(np.size(arr)**0.5)    # n = 2
        #   mat = np.reshape(arr, (n, n))   # -> [[2, 0], [0, 4]]
        hess_eval = np.reshape(
            hess_eval,
            (
                int((np.size(hess_eval)) ** 0.5),  # rows = sqrt(total elements)
                int((np.size(hess_eval)) ** 0.5),
            ),  # cols = sqrt(total elements)
        )

        # -- 2g. Build the regularized system matrix A ------------------------
        #
        # A = H + epsilon * I
        #
        # np.eye(w.size) creates an identity matrix of size N x N.
        #   For 2 variables: [[1, 0],
        #                     [0, 1]]
        #
        # SAMPLE:
        #   H   = np.array([[2., 1.], [1., 4.]])
        #   eps = 1e-7
        #   I   = np.eye(2)               # [[1, 0], [0, 1]]
        #   A   = H + eps * I
        #   # A = [[2.0000001, 1.      ],
        #   #      [1.       , 4.0000001]]
        A = hess_eval + epsilon * np.eye(w.size)
        b = grad_eval  # just an alias for readability

        # -- 2h. Solve the Newton linear system for the new w -----------------
        #
        # Newton update:  w_new = w - H_inverse * grad(g)(w)
        #
        # We NEVER explicitly invert H (expensive and unstable).
        # Instead we use `np.linalg.solve(A, rhs)` which solves A*x = rhs
        # for x efficiently.
        #
        # Rewriting the Newton update:
        #   w_new       = w - H_inverse * grad(g)(w)
        #   H * w_new   = H * w - grad(g)(w)
        #   A * w_new  ~= A * w - grad(g)(w)      (with regularization)
        #   w_new       = solve(A,  A*w - grad(g)(w))
        #
        # `np.dot(A, w)` computes the matrix-vector product A*w.
        #
        # SAMPLE (1D case for intuition):
        #   A = 2.0,  w = 3.0,  b = 6.0
        #   rhs = A*w - b = 6 - 6 = 0
        #   w_new = rhs / A = 0 / 2 = 0.0   <- found the minimum of x^2 in 1 step!
        w = np.linalg.solve(A, np.dot(A, w) - b)

        # -- 2i. Record updated values ----------------------------------------
        #
        # Append the NEW weight vector and its cost to our history lists.
        # After the loop, weight_history[0] = start, weight_history[-1] = end.
        #
        # SAMPLE:
        #   weight_history = [array([3., 3.]),   # step 0 (initial)
        #                     array([0., 0.]),   # step 1 (after 1 Newton step)
        #                     ...]
        weight_history.append(w)
        cost_history.append(g(w))

    return weight_history, cost_history


# -----------------------------------------------------------------------------
# SECTION 3: DEFINE THE COST FUNCTION TO MINIMIZE
# -----------------------------------------------------------------------------
#
# We want to find the (x, y) coordinates that make f(x,y) = x^2 + 2y^2 + xy
# as SMALL as possible (its minimum value).
#
# The theoretical minimum of this function is at (0, 0) with f(0,0) = 0.
# Newton's Method should find it quickly!
#
# WHY pack (x,y) into a single array `w`?
#   -> All optimization algorithms work on a weight VECTOR w = [w0, w1, ...]
#     This matches how neural networks store their parameters.
#
# SAMPLE alternative function you could try:
#   def my_equation(w):           # f(x,y) = (x-1)^2 + (y-2)^2
#       return (w[0]-1)**2 + (w[1]-2)**2   # minimum at (1, 2)
def my_equation(w):
    # Unpack the weight vector into named variables for clarity.
    # w[0] is the first coordinate (x), w[1] is the second (y).
    #
    # SAMPLE:
    #   w = np.array([3.0, 3.0])
    #   x = w[0]  # x = 3.0
    #   y = w[1]  # y = 3.0
    x = w[0]
    y = w[1]

    # Return the scalar cost value.
    # Python evaluates this as: (3)^2 + 2*(3)^2 + (3)*(3) = 9 + 18 + 9 = 36
    #
    # SAMPLE step-by-step at w = [3.0, 3.0]:
    #   x**2        = 3.0**2       = 9.0
    #   2.0*(y**2)  = 2.0*(3.0**2) = 18.0
    #   x*y         = 3.0*3.0      = 9.0
    #   total                      = 36.0  <- "height" of the landscape
    return x**2 + 2.0 * (y**2) + x * y


# -----------------------------------------------------------------------------
# SECTION 4: SET PARAMETERS AND RUN
# -----------------------------------------------------------------------------

# Starting guess: deliberately placed FAR from the minimum (0,0) to
# demonstrate that Newton's Method still converges quickly.
#
# SAMPLE alternatives:
#   initial_w = np.array([10.0, -5.0])   # different starting point
#   initial_w = np.array([0.1,  0.1])    # close to minimum
#
# NOTE: np.array creates a 1-D array with float64 elements.
initial_w = np.array([3.0, 3.0])

# Number of Newton steps to take.
# For a *quadratic* function like ours, Newton's Method converges in
# exactly 1 step (it's perfect for quadratics).
# For non-quadratic functions, more iterations are needed.
#
# SAMPLE: try iterations = 1 and see that cost_hist[-1] is already ~0!
iterations = 10

# Call the optimizer! The = operator unpacks the tuple (list1, list2) returned
# by newtons_method into two separate variables.
#
# SAMPLE:
#   w_hist, cost_hist = newtons_method(my_equation, max_its=5,
#                                      w=np.array([1.0, 1.0]))
#   print(w_hist)    # list of weight arrays at each step
#   print(cost_hist) # list of cost values at each step
w_hist, cost_hist = newtons_method(my_equation, max_its=iterations, w=initial_w)


# -----------------------------------------------------------------------------
# SECTION 5: PRINT RESULTS
# -----------------------------------------------------------------------------

# `w_hist[-1]` uses Python's negative indexing: -1 means the LAST element.
# SAMPLE:
#   lst = [10, 20, 30, 40]
#   lst[-1]  ->  40   (last element)
#   lst[-2]  ->  30   (second to last)
final_position = w_hist[-1]
final_cost = cost_hist[-1]

print("--- Optimization Finished ---")

# f-strings: the `f"..."` prefix lets you embed expressions inside {}.
# SAMPLE:
#   name = "Alice"; age = 30
#   print(f"My name is {name} and I am {age} years old.")
#   # -> "My name is Alice and I am 30 years old."
print(f"Final Coordinates Found: {final_position}")

# `:.8f` formats the float to 8 decimal places (e.g., 0.00000000).
# SAMPLE:
#   val = 0.000000013
#   print(f"Value: {val:.8f}")  # -> "Value: 0.00000001"
print(f"Final Cost (Height): {final_cost:.8f}")


# -----------------------------------------------------------------------------
# SECTION 6: MATHEMATICAL VALIDATION
# -----------------------------------------------------------------------------
#
# After finding a candidate minimum, we mathematically VERIFY it using two
# conditions from calculus:
#   1. grad(g)(w*) ~= 0   (gradient is zero at a stationary point)
#   2. All eigenvalues of H(w*) > 0  (Hessian is positive-definite -> minimum)
#
# If only condition 1 holds but NOT 2, the point might be a saddle point or max.

# Re-evaluate gradient and Hessian at the FINAL position w*.
# We call the functions again (rather than reusing loop values) for clarity.
#
# SAMPLE:
#   grad(my_equation)(np.array([0., 0.]))     # -> [0., 0.] (zero gradient)
#   hessian(my_equation)(np.array([0., 0.])) # -> [[2.,1.],[1.,4.]]
final_gradient = grad(my_equation)(final_position)
final_hessian = hessian(my_equation)(final_position)

# -- Gradient norm ------------------------------------------------------------
#
# The "norm" is the *length* of a vector:  ||v|| = sqrt(v1^2 + v2^2 + ...)
# At a true minimum, the gradient vector should be the zero vector [0, 0],
# so its norm (length) should be approximately 0.
#
# SAMPLE:
#   v = np.array([3.0, 4.0])
#   np.linalg.norm(v)  -> 5.0   (classic 3-4-5 triangle)
#
#   v = np.array([0.0, 0.0])
#   np.linalg.norm(v)  -> 0.0   <- what we want at the minimum
grad_norm = np.linalg.norm(final_gradient)

# -- Hessian eigenvalues ------------------------------------------------------
#
# Eigenvalues of the Hessian tell us the SHAPE of the function near w*:
#   * All eigenvalues > 0  ->  bowl shape  ->  LOCAL MINIMUM
#   * All eigenvalues < 0  ->  hill shape  ->  LOCAL MAXIMUM
#   * Mixed signs          ->  saddle shape -> SADDLE POINT (not a min!)
#
# SAMPLE:
#   H = np.array([[2., 0.], [0., 4.]])
#   np.linalg.eigvals(H)  -> [2., 4.]   <- both positive, it's a minimum
#
#   H_saddle = np.array([[2., 0.], [0., -1.]])
#   np.linalg.eigvals(H_saddle)  -> [2., -1.]  <- mixed, it's a saddle point!
eigenvalues = np.linalg.eigvals(final_hessian)

print("\n--- Mathematical Validation ---")

# `:.6e` formats the number in scientific notation with 6 significant figures.
# SAMPLE:
#   val = 0.0000000123
#   print(f"{val:.6e}")   # -> "1.230000e-08"
print(f"1. Gradient Norm: {grad_norm:.6e} (Should be very close to 0)")
print(f"2. Hessian Eigenvalues: {eigenvalues} (All must be POSITIVE for a minimum)")

# -- Final success/failure check ----------------------------------------------
#
# `grad_norm < 1e-4`              -> checks if gradient is essentially zero
# `all(val > 0 for val in ...)` -> checks if ALL eigenvalues are positive
#
# `all(...)` is a Python built-in that returns True only if EVERY element
# of the iterable satisfies the condition.
#
# SAMPLE:
#   all([True,  True,  True])      -> True
#   all([True,  False, True])      -> False  (one element is False)
#   all(x > 0 for x in [2, 4, 6]) -> True
#   all(x > 0 for x in [2,-1, 6]) -> False
if grad_norm < 1e-4 and all(val > 0 for val in eigenvalues):
    print("\nSUCCESS: Your algorithm successfully located a valid local minimum!")
else:
    print(
        "\nWARNING: The point found might be a saddle point, maximum, or hasn't converged."
    )
