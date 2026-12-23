from equations.ai.secondDegree.examples.third.AbstractExampleThird2Equation import *


class ExampleThird2ProblemLoss(AbstractExampleThird2Equation):
    def __init__(self, space: Space, weight_pde: float = 1, weight_conditions: float = 1):
        super().__init__(
            SolutionFunction(space, loss_function=LossSimple(weight_pde=weight_pde,
                                                             weight_conditions=weight_conditions)))


class LossSimple(Loss):
    def __init__(self, weight_pde: float = 1, weight_conditions: float = 1):
        self.weight_conditions = weight_conditions
        self.weight_pde = weight_pde

    @tensorflow.function
    def _condition(self, function, *args):
        x, y = args[0], args[1]
        return boundary_conditions(function, x, y)

    def _pde_weight(self):
        return self.weight_pde

    def _condition_weight(self):
        return self.weight_conditions
