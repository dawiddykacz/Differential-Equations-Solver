from equations.ai.secondDegree.examples.third.simple.ExampleSimpleThird2ProblemLoss import \
    ExampleSimpleThird2ProblemLoss
from objects.TaskData import *


class ExampleSimpleThird2ProblemLossTask(TaskData):
    def __init__(self):
        super().__init__(SpaceRanges(10, Range(0, 1), Range(0, 1)),
                         f"3 example simple problem loss")

    def get_equation(self):
        return ExampleSimpleThird2ProblemLoss(self.get_space_range().split())

    def get_plot_title(self):
        return f"3 example simple problem loss"
