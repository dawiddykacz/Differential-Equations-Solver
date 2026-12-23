import math
import numpy
import tensorflow

from objects.Equation import *

one = tensorflow.constant(1.0, dtype=tensorflow.float64)
zero = tensorflow.constant(0.0, dtype=tensorflow.float64)
half = tensorflow.constant(0.5, dtype=tensorflow.float64)
exp_half = tensorflow.constant(math.exp(0.5), dtype=tensorflow.float64)


def exact_solution(x, y):
    return tensorflow.exp((tensorflow.square(x) + tensorflow.square(y)) * half)


def boundary_ansatz(x, y, n):
    g_x0 = tensorflow.exp(tensorflow.square(y) * half)
    g_x1 = tensorflow.exp((one + tensorflow.square(y)) * half)
    g_y0 = tensorflow.exp(tensorflow.square(x) * half)
    g_y1 = tensorflow.exp((tensorflow.square(x) + one) * half)

    u_b = (
        (one - x) * g_x0
        + x * g_x1
        + (one - y) * g_y0
        + y * g_y1
        - ((one - x) + x * exp_half) * ((one - y) + y * exp_half)
    )
    return u_b + x * (one - x) * y * (one - y) * n


def boundary_conditions(function, x, y):
    zeros_x = tensorflow.zeros_like(x, dtype=tensorflow.float64)
    zeros_y = tensorflow.zeros_like(y, dtype=tensorflow.float64)
    ones_x = tensorflow.ones_like(x, dtype=tensorflow.float64)
    ones_y = tensorflow.ones_like(y, dtype=tensorflow.float64)

    w1 = function(zeros_x, y) - tensorflow.exp(tensorflow.square(y) * half)
    w2 = function(ones_x, y) - tensorflow.exp((one + tensorflow.square(y)) * half)
    w3 = function(x, zeros_y) - tensorflow.exp(tensorflow.square(x) * half)
    w4 = function(x, ones_y) - tensorflow.exp((tensorflow.square(x) + one) * half)

    return tensorflow.concat([w1, w2, w3, w4], axis=0)


def condition_bc(function, x, y, noise=0):
    return tensorflow.square(function(x, y) - exact_solution(x, y) + noise)


class AbstractExampleThird2Equation(Equation):
    def __init__(self, solution: AISolution):
        super().__init__(
            solution,
            ExactSolution(),
            "(x^2+y^2)u_xx + (cos(xy)+e^(xy))u_xy + (x^3+y^2-sin(x^2+y^2))u_yy + 3cos(x)y^2 u_x + e^(-x^2-y^2)u_y = f(x,y)",
        )


class SolutionFunction(AISolution):
    def calculate(self, *vars):
        x = vars[0]
        y = vars[1]

        return super().calculate(x, y)


class Loss(LossFunction):

    def _a21_coefficient(self, x_var, y_var):
        return tensorflow.exp(x_var * y_var)

    @tensorflow.function
    def _left_side_of_the_equation(self, function, *x):
        x_var = x[0]
        y_var = x[1]

        with tensorflow.GradientTape(persistent=True) as tape2:
            tape2.watch(x_var)
            tape2.watch(y_var)

            with tensorflow.GradientTape() as tape1:
                tape1.watch(x_var)
                tape1.watch(y_var)
                z = function(x_var, y_var)

            differential_x, differential_y = tape1.gradient(z, [x_var, y_var])

        if differential_x is None:
            differential_x = tensorflow.zeros_like(x_var)
        if differential_y is None:
            differential_y = tensorflow.zeros_like(y_var)

        differential_x2 = tape2.gradient(differential_x, x_var)
        differential_xy = tape2.gradient(differential_x, y_var)
        differential_y2 = tape2.gradient(differential_y, y_var)

        del tape2

        if differential_x2 is None:
            differential_x2 = tensorflow.zeros_like(x_var)
        if differential_xy is None:
            differential_xy = tensorflow.zeros_like(x_var)
        if differential_y2 is None:
            differential_y2 = tensorflow.zeros_like(y_var)

        x2 = tensorflow.square(x_var)
        y2 = tensorflow.square(y_var)
        xy = x_var * y_var

        a11 = x2 + y2
        a12 = tensorflow.cos(xy)
        a21 = self._a21_coefficient(x_var, y_var)
        a22 = x_var * x2 + y2 - tensorflow.sin(x2 + y2)
        b1 = tensorflow.constant(3.0, dtype=tensorflow.float64) * tensorflow.cos(x_var) * y2
        b2 = tensorflow.exp(-x2 - y2)

        return (
            a11 * differential_x2
            + (a12 + a21) * differential_xy
            + a22 * differential_y2
            + b1 * differential_x
            + b2 * differential_y
        )

    @tensorflow.function
    def _right_side_of_the_equation(self, function, *x):
        x_var = x[0]
        y_var = x[1]

        x2 = tensorflow.square(x_var)
        y2 = tensorflow.square(y_var)
        xy = x_var * y_var

        u_exact = exact_solution(x_var, y_var)
        bracket = (
            (x2 + y2) * (one + x2)
            + (tensorflow.cos(xy) + tensorflow.exp(xy)) * xy
            + (x_var * x2 + y2 - tensorflow.sin(x2 + y2)) * (one + y2)
            + tensorflow.constant(3.0, dtype=tensorflow.float64) * x_var * y2 * tensorflow.cos(x_var)
            + y_var * tensorflow.exp(-x2 - y2)
        )
        return u_exact * bracket


class ExactSolution(Function):
    def calculate(self, *vars):
        x = vars[0]
        y = vars[1]

        return exact_solution(x, y)
