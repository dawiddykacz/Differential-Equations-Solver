from objects.TaskData import *
from equations.ai.secondDegree.examples.third.simple.ExampleSimpleThird2EquationLossWithTrainableVariable import \
    ExampleSimpleThird2EquationLossWithTrainableVariable


class ExampleSimpleThird2ProblemLossTaskWithTrainableVariable(TaskData):
    def __init__(self, with_noise: bool, weight_pde: float = 1, weight_data: float = 1):
        super().__init__(SpaceRanges(10, Range(0, 1), Range(0, 1)),
                         f"3 example simple problem loss  "
                         f"with noise {with_noise},"
                         f" weight_pde {weight_pde}"
                         f" weight_data {weight_data}")
        self.with_noise = with_noise
        self.weight_pde = weight_pde
        self.weight_data = weight_data

    def get_equation(self):
        return ExampleSimpleThird2EquationLossWithTrainableVariable(self.get_space_range().split(),
                                                                    with_noise=self.with_noise,
                                                                    weight_pde=self.weight_pde,
                                                                    weight_data=self.weight_data)

    def get_plot_title(self):
        return f"3 example simple problem loss"
