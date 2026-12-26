from equations.ai.secondDegree.examples.third.AbstractExampleThird2Equation import *


class ExampleSimpleThird2ProblemLoss(AbstractExampleThird2Equation):
    def __init__(self, space: Space):
        super().__init__(SimpleSolutionFunction(space, loss_function=LossSimple()))


class SimpleSolutionFunction(SolutionFunction):
    def calculate(self, *vars):
        x = vars[0]
        y = vars[1]

        n = super().calculate(x, y)
        return boundary_ansatz(x, y, n)


class LossSimple(Loss):
    pass
