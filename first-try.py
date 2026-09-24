import numpy as np
import random

# 1D Input feature (x) and scalar target output (y)
# x = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
# y = np.array([2.2, 3.8, 6.1, 7.9, 10.2])

x = [1.0, 2.0, 3.0, 4.0, 5.0]
y = [2.2, 3.8, 6.1, 7.9, 10.2]

# I need to find a random point
# for that point I need to calculate the Error
# With the current random point position, that is it's y intercept, slope, error - consider this as a separate graph
# We need to find the slope of this system.

# w = random.choice(x)
# m = random.choice(x)
w = 3
m = 2
# need to understand how to pick the random y intercept, the slope. For now, guess this is fine.
# Guess I need to now, make this line pass through the input data i.e x . Calculate how far off this prediction
# was made made from the actual data points, so need to calculate the each gaps (between the line and the input data point, )
# But how ? I never worked in equations in generally.

def specialLineEQ (m, w, x): # y = mx + b
    return (m * x) + w

def howFarAway (coordinates):
    y = specialLineEQ(m,w, coordinates[0])
    return y - coordinates[1]

def captureErrors(points):
    rawErrors = []
    for point in points:
        rawErrors.append(howFarAway(point))
    return rawErrors

def procError(errors : list[int | float]):
    totalErrorVal = 0
    for _, error in enumerate(errors):
        totalErrorVal += abs(error) * abs(error)
    return totalErrorVal/len(errors)

def makeCoordinates():
    collect = []
    for ind, point in enumerate(x):
        collect.append([x[ind], y [ind]])
    return collect


print(procError(captureErrors(makeCoordinates())))

# ── Newton's Method optimizer ─────────────────────────────────────────────────
# MSE = (1/n) * sum((m*x_i + w - y_i)^2)
#
# Gradient (1st derivatives):
#   dMSE/dm = (2/n) * sum(error_i * x_i)
#   dMSE/dw = (2/n) * sum(error_i)
#
# Hessian (2nd derivatives) — constant for quadratic MSE:
#   d²MSE/dm²   = (2/n) * sum(x_i²)
#   d²MSE/dw²   = 2
#   d²MSE/dm dw = (2/n) * sum(x_i)
#
# Newton step: [m, w] -= H⁻¹ @ gradient
# Because MSE is quadratic, this converges in ONE step.

def computeGradient(points, m, w):
    n = len(points)
    dL_dm = 0.0
    dL_dw = 0.0
    for x_i, y_i in points:
        error = (m * x_i + w) - y_i   # raw error for this point
        dL_dm += error * x_i
        dL_dw += error
    return (2/n) * dL_dm, (2/n) * dL_dw

def computeHessian(points):
    n = len(points)
    h_mm   = (2/n) * sum(x_i**2 for x_i, _ in points)
    h_ww   = 2.0
    h_mw   = (2/n) * sum(x_i for x_i, _ in points)   # off-diagonal (same both ways)
    return h_mm, h_ww, h_mw

def invert2x2(h_mm, h_ww, h_mw):
    # H = [[h_mm, h_mw], [h_mw, h_ww]]
    det = h_mm * h_ww - h_mw ** 2
    # H⁻¹ = (1/det) * [[h_ww, -h_mw], [-h_mw, h_mm]]
    return h_ww/det, h_mm/det, -h_mw/det   # inv_mm, inv_ww, inv_mw

def newtonStep(points, m, w):
    gm, gw         = computeGradient(points, m, w)
    h_mm, h_ww, h_mw = computeHessian(points)
    inv_mm, inv_ww, inv_mw = invert2x2(h_mm, h_ww, h_mw)

    # H⁻¹ @ [gm, gw]
    delta_m = inv_mm * gm + inv_mw * gw
    delta_w = inv_mw * gm + inv_ww * gw

    new_m = m - delta_m   # updated slope
    new_w = w - delta_w   # updated y-intercept
    return new_m, new_w
# ──────────────────────────────────────────────────────────────────────────────


points = makeCoordinates()
print(newtonStep(points, m, w))