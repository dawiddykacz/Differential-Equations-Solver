from equations.ai.secondDegree.examples.third.AbstractExampleThird2EquationWithTrainableVariable import *


class ExampleSimpleThird2EquationLossWithTrainableVariable(AbstractExampleThird2EquationWithTrainableVariable):
    def __init__(self, space: Space, with_noise: bool, weight_pde: float = 1,
                 weight_data: float = 1):
        t = TrainableVariables([0.5])

        super().__init__(
            SimpleSolutionFunction(space, loss_function=LossSimple(t, with_noise,
                                                                   weight_pde=weight_pde,
                                                                   weight_data=weight_data),
                                   trainable_variables=t,
                                   exact_trainable_variables=[1.0]))


class SimpleSolutionFunction(SolutionFunction):
    def calculate(self, *vars):
        x = vars[0]
        y = vars[1]

        n = super().calculate(x, y)
        return boundary_ansatz(x, y, n)


class LossSimple(LossWithTrainableVariable):
    def __init__(self, t: TrainableVariables, with_noise: bool, weight_pde: float = 1,
                 weight_data: float = 1):
        super().__init__(t, with_noise)

        self.weight_pde = weight_pde
        self.weight_data = weight_data

    def _pde_weight(self):
        return self.weight_pde

    def _condition_data_weight(self):
        return self.weight_data
