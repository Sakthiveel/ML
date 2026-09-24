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

def calcError(points):
    rawErrors = []
    for point in points:
        rawErrors.append(howFarAway(point))
    return rawErrors

def makeCoordinates():
    collect = []
    for ind, point in enumerate(x):
        collect.append([x[ind], y [ind]])
    return collect

print(makeCoordinates())
print(calcError(makeCoordinates()))