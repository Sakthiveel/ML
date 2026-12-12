input_values = [1.0, 2.0, 3.0, 4.0, 5.0]
observed_outputs = [
    2.2,
    3.8,
    6.1,
    7.9,
    10.2,
]  # what the fuck is observed output. No idea ?

initial_intercept = 3
initial_slope = 2


def predict_output(slope, intercept, input_value):
    # Predicted output = slope * input + intercept (the line equation y = mx + b).
    return (slope * input_value) + intercept


def calculate_prediction_error(data_point):
    predicted_output = predict_output(initial_slope, initial_intercept, data_point[0])
    return predicted_output - data_point[1]


def collect_prediction_errors(data_points):
    prediction_errors = []
    for data_point in data_points:
        prediction_errors.append(calculate_prediction_error(data_point))
    return prediction_errors


def calculate_mean_squared_error(prediction_errors: list[int | float]):
    sum_of_squared_errors = 0
    for prediction_error in prediction_errors:
        sum_of_squared_errors += abs(prediction_error) * abs(prediction_error)
    return sum_of_squared_errors / len(prediction_errors)


def pair_inputs_with_observed_outputs():
    data_points = []
    for sample_index, input_value in enumerate(input_values):
        data_points.append([input_value, observed_outputs[sample_index]])
    return data_points


# -- Linear regression optimizer ----------------------------------------------
# Each data point is [input_value, observed_output].
# Start with guesses for the slope and intercept, then choose an optimizer.
#
# MSE loss = average of (slope * input_value + intercept - observed_output)^2.
#
# Usage:
#   optimizer = LinearRegressionOptimizer(data_points, initial_slope=2, initial_intercept=3)
#   fitted_slope, fitted_intercept = optimizer.newton()
#   fitted_slope, fitted_intercept = optimizer.gradient_descent(
#       learning_rate=0.01, number_of_steps=1000
#   )
# ------------------------------------------------------------------------------


class LinearRegressionOptimizer:
    def __init__(
        self, data_points: list, initial_slope: float, initial_intercept: float
    ):
        self.data_points = data_points
        self.slope = initial_slope
        self.intercept = initial_intercept

    # -- shared helpers --------------------------------------------------------

    def _calculate_mean_squared_error(self, slope, intercept) -> float:
        """Measure the loss for the supplied slope and intercept."""
        number_of_samples = len(self.data_points)
        sum_of_squared_errors = sum(
            (slope * input_value + intercept - observed_output) ** 2
            for input_value, observed_output in self.data_points
        )
        return sum_of_squared_errors / number_of_samples

    def _calculate_loss_gradients(self, slope, intercept) -> tuple:
        """
        First-order partial derivatives of the mean squared error.

        slope_gradient = (2 / number_of_samples) * sum(error * input_value)
        intercept_gradient = (2 / number_of_samples) * sum(error)

        Returns (slope_gradient, intercept_gradient).
        """
        number_of_samples = len(self.data_points)
        sum_of_error_times_input = 0.0
        sum_of_errors = 0.0
        for input_value, observed_output in self.data_points:
            prediction_error = (slope * input_value + intercept) - observed_output
            sum_of_error_times_input += prediction_error * input_value
            sum_of_errors += prediction_error
        return (
            (2 / number_of_samples) * sum_of_error_times_input,
            (2 / number_of_samples) * sum_of_errors,
        )

    def _calculate_hessian(self) -> tuple:
        """
        The Hessian contains the loss's second-order partial derivatives.
        They are constant for this quadratic loss.

        slope_curvature: derivative twice with respect to slope.
        intercept_curvature: derivative twice with respect to intercept.
        mixed_curvature: derivative with respect to slope and intercept.

        Hessian = [[slope_curvature, mixed_curvature],
                   [mixed_curvature, intercept_curvature]]
        """
        number_of_samples = len(self.data_points)
        slope_curvature = (2 / number_of_samples) * sum(
            input_value**2 for input_value, _ in self.data_points
        )
        intercept_curvature = 2.0
        mixed_curvature = (2 / number_of_samples) * sum(
            input_value for input_value, _ in self.data_points
        )
        return slope_curvature, intercept_curvature, mixed_curvature

    @staticmethod
    def _invert_hessian(slope_curvature, intercept_curvature, mixed_curvature) -> tuple:
        """
        Invert the symmetric 2x2 Hessian matrix.

        inverse = (1 / determinant) * [[intercept_curvature, -mixed_curvature],
                                      [-mixed_curvature, slope_curvature]]

        Returns the slope diagonal, intercept diagonal, and shared off-diagonal
        entries of that inverse matrix.
        """
        determinant = slope_curvature * intercept_curvature - mixed_curvature**2
        return (
            intercept_curvature / determinant,
            slope_curvature / determinant,
            -mixed_curvature / determinant,
        )

    # -- optimization algorithms -----------------------------------------------

    def newton(self) -> tuple:
        """
        Newton's method uses the gradient and the inverse Hessian.
        For this quadratic loss with an invertible Hessian, one update reaches
        the minimum in exact arithmetic.

        [slope, intercept] -= inverse_hessian @ loss_gradients
        """
        slope_gradient, intercept_gradient = self._calculate_loss_gradients(
            self.slope, self.intercept
        )
        slope_curvature, intercept_curvature, mixed_curvature = (
            self._calculate_hessian()
        )
        inverse_slope_entry, inverse_intercept_entry, inverse_cross_entry = (
            self._invert_hessian(slope_curvature, intercept_curvature, mixed_curvature)
        )

        # Multiply the inverse Hessian by the two loss gradients.
        slope_adjustment = (
            inverse_slope_entry * slope_gradient
            + inverse_cross_entry * intercept_gradient
        )
        intercept_adjustment = (
            inverse_cross_entry * slope_gradient
            + inverse_intercept_entry * intercept_gradient
        )

        self.slope -= slope_adjustment
        self.intercept -= intercept_adjustment
        return self.slope, self.intercept

    def gradient_descent(
        self, learning_rate: float = 0.01, number_of_steps: int = 1000
    ) -> tuple:
        """
        Use first-order derivatives to update the two parameters repeatedly:
          slope -= learning_rate * slope_gradient
          intercept -= learning_rate * intercept_gradient
        """
        slope, intercept = self.slope, self.intercept
        for step_index in range(number_of_steps):
            slope_gradient, intercept_gradient = self._calculate_loss_gradients(
                slope, intercept
            )
            slope -= learning_rate * slope_gradient
            intercept -= learning_rate * intercept_gradient
            if step_index % 100 == 0:
                print(
                    f"  step {step_index:4d}  "
                    f"MSE={self._calculate_mean_squared_error(slope, intercept):.6f}  "
                    f"slope={slope:.4f}  intercept={intercept:.4f}"
                )
        self.slope, self.intercept = slope, intercept
        return self.slope, self.intercept


# ------------------------------------------------------------------------------

data_points = pair_inputs_with_observed_outputs()
print(
    calculate_mean_squared_error(
        collect_prediction_errors(pair_inputs_with_observed_outputs())
    )
)

# Try Newton's method.
newton_optimizer = LinearRegressionOptimizer(
    data_points, initial_slope=2, initial_intercept=3
)
print("Newton ->", newton_optimizer.newton())

# Try gradient descent, starting again from the same initial guesses.
gradient_descent_optimizer = LinearRegressionOptimizer(
    data_points, initial_slope=2, initial_intercept=3
)
print(
    "Gradient Descent ->",
    gradient_descent_optimizer.gradient_descent(
        learning_rate=0.01, number_of_steps=1000
    ),
)
