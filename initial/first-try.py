import random

x = [1.0, 2.0, 3.0, 4.0, 5.0]
y = [2.2, 3.8, 6.1, 7.9, 10.2]

w = 3
m = 2

def specialLineEQ(m, w, x):  # y = mx + b
    return (m * x) + w

def howFarAway(coordinates):
    predicted = specialLineEQ(m, w, coordinates[0])
    return predicted - coordinates[1]

def captureErrors(points):
    rawErrors = []
    for point iverticaln points:
        rawErrors.append(howFarAway(point))
    return rawErrors

def procError(errors: list[int | float]):
    totalErrorVal = 0
    for _, error in enumerate(errors):
        totalErrorVal += abs(error) * abs(error)
    return totalErrorVal / len(errors)

def makeCoordinates():
    collect = []
    for ind, point in enumerate(x):
        collect.append([x[ind], y[ind]])
    return collect


# -- Optimizer -----------------------------------------------------------------
# A single class that bundles all optimization techniques.
# Initialize with your data points and starting guesses for m and w, then
# call whichever algorithm you want.
#
# MSE loss = (1/n) * sum((m*x_i + w - y_i)^2)
#
# Usage:
#   opt = Optimizer(points, m=2, w=3)
#   m, w = opt.newton()
#   m, w = opt.gradient_descent(lr=0.01, epochs=1000)
# ------------------------------------------------------------------------------

class Optimizer:
    def __init__(self, points: list, m: float, w: float):
        self.points = points   # list of [x_i, y_i]
        self.m = m             # slope (initial guess)
        self.w = w             # y-intercept (initial guess)

    # -- shared helpers --------------------------------------------------------

    def _mse(self, m, w) -> float:
        """Mean Squared Error for a given m and w."""
        n = len(self.points)
        total = sum((m * x_i + w - y_i) ** 2 for x_i, y_i in self.points)
        return total / n

    def _gradient(self, m, w) -> tuple:
        """
        First-order partial derivatives of MSE.
          dMSE/dm = (2/n) * sum(error_i * x_i)
          dMSE/dw = (2/n) * sum(error_i)
        Returns (dL_dm, dL_dw).
        """
        n = len(self.points)
        dL_dm = 0.0
        dL_dw = 0.0
        for x_i, y_i in self.points:
            error = (m * x_i + w) - y_i
            dL_dm += error * x_i
            dL_dw += error
        return (2 / n) * dL_dm, (2 / n) * dL_dw

    def _hessian(self) -> tuple:
        """
        Second-order partial derivatives of MSE (constant for quadratic loss).
          d2MSE/dm2   = (2/n) * sum(x_i^2)
          d2MSE/dw2   = 2
          d2MSE/dmdw  = (2/n) * sum(x_i)   <- off-diagonal, symmetric
        Returns (h_mm, h_ww, h_mw).
        """
        n = len(self.points)
        h_mm = (2 / n) * sum(x_i ** 2 for x_i, _ in self.points)
        h_ww = 2.0
        h_mw = (2 / n) * sum(x_i for x_i, _ in self.points)
        return h_mm, h_ww, h_mw

    @staticmethod
    def _invert_2x2(h_mm, h_ww, h_mw) -> tuple:
        """
        Analytically inverts the 2x2 symmetric Hessian:
          H     = [[h_mm, h_mw],
                   [h_mw, h_ww]]
          H^-1  = (1/det) * [[h_ww, -h_mw],
                              [-h_mw, h_mm]]
        Returns (inv_mm, inv_ww, inv_mw).
        """
        det = h_mm * h_ww - h_mw ** 2
        return h_ww / det, h_mm / det, -h_mw / det

    # -- optimization algorithms -----------------------------------------------

    def newton(self) -> tuple:
        """
        Newton's Method.
        Uses both gradient (1st derivative) and Hessian (2nd derivative) to
        jump directly to the minimum. For quadratic MSE this converges in
        exactly ONE step.

        Update rule:  [m, w] -= H^-1 @ gradient
        """
        gm, gw = self._gradient(self.m, self.w)
        h_mm, h_ww, h_mw = self._hessian()
        inv_mm, inv_ww, inv_mw = self._invert_2x2(h_mm, h_ww, h_mw)

        # Matrix-vector product: H^-1 @ [gm, gw]
        delta_m = inv_mm * gm + inv_mw * gw
        delta_w = inv_mw * gm + inv_ww * gw

        self.m -= delta_m
        self.w -= delta_w
        return self.m, self.w

    def v1_gradient_descent(self, lr: float = 0.01, epochs: int = 1000) -> tuple:
        """
        Vanilla Gradient Descent.
        Only uses the gradient (1st derivative). Needs a learning rate and
        many iterations to converge -- unlike Newton which is one-shot.

        Update rule each step:
          m -= lr * dMSE/dm
          w -= lr * dMSE/dw
        """
        m, w = self.m, self.w
        for epoch in range(epochs):
            gm, gw = self._gradient(m, w)
            m -= lr * gm
            w -= lr * gw
            if epoch % 100 == 0:
                print(f"  epoch {epoch:4d}  MSE={self._mse(m, w):.6f}  m={m:.4f}  w={w:.4f}")
        self.m, self.w = m, w
        return self.m, self.w

# ------------------------------------------------------------------------------


points = makeCoordinates()
print(procError(captureErrors(makeCoordinates())))

# Try Newton's method
opt = Optimizer(points, m=2, w=3)
print("Newton ->", opt.newton())

# Try Gradient Descent
opt2 = Optimizer(points, m=2, w=3)
print("Gradient Descent ->", opt2.v1_gradient_descent(lr=0.01, epochs=1000))
