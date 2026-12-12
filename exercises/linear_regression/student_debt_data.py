# Machine Learning Refined, Chapter 5, Exercise 5.1.
# Source: https://github.com/neonwatty/machine-learning-refined/tree/main/exercises
# Original file: mlrefined_datasets/superlearn_datasets/student_debt_data.csv
# Each pair is (year as encoded in the source, total US student debt in trillions of dollars).
# Original year values and debt amounts are preserved. No training code included.
from autograd import grad

student_debt = [
    (2004.2, 0.26),
    (2004.5, 0.26),
    (2004.8, 0.33),
    (2005, 0.35),
    (2005.2, 0.36),
    (2005.5, 0.37),
    (2005.8, 0.38),
    (2006, 0.39),
    (2006.2, 0.43),
    (2006.5, 0.44),
    (2006.8, 0.45),
    (2007, 0.48),
    (2007.2, 0.51),
    (2007.5, 0.51),
    (2007.8, 0.53),
    (2008, 0.55),
    (2008.2, 0.58),
    (2008.5, 0.59),
    (2008.8, 0.61),
    (2009, 0.64),
    (2009.2, 0.66),
    (2009.5, 0.68),
    (2009.8, 0.69),
    (2010, 0.72),
    (2010.2, 0.76),
    (2010.5, 0.76),
    (2010.8, 0.78),
    (2011, 0.81),
    (2011.2, 0.81),
    (2011.5, 0.85),
    (2011.8, 0.87),
    (2012, 0.87),
    (2012.2, 0.9),
    (2012.5, 0.91),
    (2012.8, 0.96),
    (2013, 0.97),
    (2013.2, 0.99),
    (2013.5, 0.99),
    (2013.8, 1.03),
    (2014, 1.08),
]

base_debt_amount = 0.45
yearly_rate = 5.00  # percentage
TRAINING_STEPS = 400
LEARNING_RATE = 0.03


# Revisit later: using a percentage can work; it does not have to be replaced.
# Adding the same percentage of the original base each year gives a straight line;
# applying it to the previous year's balance instead gives compound growth.
# Currently the year is ignored, so training fits one constant prediction.
# Include elapsed years during training before interpreting the rate as yearly growth.
def g(base_debt_amount, yearly_rate):
    sum_of_squared_amt = 0
    for _, actual_debt_amount in student_debt:
        predicted_debt_amount = base_debt_amount * (1 + yearly_rate / 100)
        error = predicted_debt_amount - actual_debt_amount
        sum_of_squared_amt += error**2
    return sum_of_squared_amt / len(student_debt)


base_debt_derivative = grad(g, 0)
yearly_rate_derivative = grad(g, 1)

for step in range(1, TRAINING_STEPS + 1):
    print("Hello")
    base_debt_derivative_value = base_debt_derivative(base_debt_amount, yearly_rate)
    yearly_rate_derivative_value = yearly_rate_derivative(base_debt_amount, yearly_rate)

    new_debt_amt = base_debt_amount - LEARNING_RATE * base_debt_derivative_value
    new_yearly_rate = yearly_rate - LEARNING_RATE * yearly_rate_derivative_value

    print("Slope = ", base_debt_derivative_value)
    print("New Debt Amt =", new_debt_amt)
    print("New Yearly Rate =", new_yearly_rate)

    base_debt_amount = new_debt_amt
    yearly_rate = new_yearly_rate
