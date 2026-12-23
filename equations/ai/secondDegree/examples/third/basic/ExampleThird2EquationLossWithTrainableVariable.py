from equations.ai.secondDegree.examples.third.AbstractExampleThird2EquationWithTrainableVariable import *


class ExampleThird2EquationLossWithTrainableVariable(AbstractExampleThird2EquationWithTrainableVariable):
    def __init__(self, space: Space, with_noise: bool, weight_pde: float = 1,
                 weight_conditions: float = 1, weight_data: float = 1):
        t = TrainableVariables([0.5])

        super().__init__(
            SolutionFunction(space, loss_function=LossSimple(t, with_noise,
                                                             weight_pde=weight_pde,
                                                             weight_conditions=weight_conditions,
                                                             weight_data=weight_data), trainable_variables=t,
                             exact_trainable_variables=[1.0]))


class LossSimple(LossWithTrainableVariable):
    def __init__(self, t: TrainableVariables, with_noise: bool, weight_pde: float = 1,
                 weight_conditions: float = 1, weight_data: float = 1):
        super().__init__(t, with_noise)

        self.weight_pde = weight_pde
        self.weight_conditions = weight_conditions
        self.weight_data = weight_data

    @tensorflow.function
    def _condition(self, function, *args):
        x, y = args[0], args[1]
        return boundary_conditions(function, x, y)

    def _pde_weight(self):
        return self.weight_pde

    def _condition_weight(self):
        return self.weight_conditions

    def _condition_data_weight(self):
        return self.weight_data
