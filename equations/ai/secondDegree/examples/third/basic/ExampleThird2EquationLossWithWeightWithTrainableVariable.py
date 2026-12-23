from equations.ai.secondDegree.examples.WangHelper import calculate_wang
from equations.ai.secondDegree.examples.third.AbstractExampleThird2EquationWithTrainableVariable import *


def choose_loss(is_calculating_wang_grads: bool):
    if is_calculating_wang_grads:
        return LossSimpleWithWeightGrads
    return LossSimple


class ExampleThird2EquationLossWithWeightWithTrainableVariable(AbstractExampleThird2EquationWithTrainableVariable):
    def __init__(self, space: Space, with_noise: bool, alpha: float,
                 weight_pde: float = 1,
                 weight_conditions: float = 1,
                 weight_data: float = 1,
                 eps: float = 1e-8,
                 is_calculating_wang_grads: bool = False):
        trainable_variables = TrainableVariables([0.5])
        non_trainable_variables = TrainableVariables([1, 1], trainable=False)
        super().__init__(
            SolutionFunction(space,
                             loss_function=choose_loss(is_calculating_wang_grads)(
                                 trainable_variables=trainable_variables,
                                 non_trainable_variables=non_trainable_variables,
                                 with_noise=with_noise,
                                 alpha=alpha,
                                 weight_pde=weight_pde,
                                 weight_conditions=weight_conditions,
                                 weight_data=weight_data,
                                 eps=eps),
                             trainable_variables=trainable_variables,
                             non_trainable_variables=non_trainable_variables,
                             exact_trainable_variables=[1.0]))


class LossSimple(LossWithTrainableVariable):
    def __init__(self, trainable_variables: TrainableVariables,
                 non_trainable_variables: TrainableVariables, with_noise: bool,
                 alpha: float, weight_pde: float = 1,
                 weight_conditions: float = 1, weight_data: float = 1,
                 eps: float = 1e-8):
        super().__init__(trainable_variables, with_noise)

        self.__non_trainable_variables = non_trainable_variables
        self.__alpha = alpha
        self.__first_alpha = alpha
        self.weight_pde = weight_pde
        self.weight_conditions = weight_conditions
        self.weight_data = weight_data
        self.eps = eps

    @tensorflow.function
    def _condition(self, function, *args):
        x, y = args[0], args[1]
        return boundary_conditions(function, x, y)

    def _pde_weight(self):
        return self.weight_pde

    def _condition_data_weight(self):
        return self.weight_data * self.__non_trainable_variables.get_variables()[1]

    def _condition_weight(self):
        return self.weight_conditions * self.__non_trainable_variables.get_variables()[0]

    def _condition_grad_weight(self):
        return self.__non_trainable_variables.get_variables()[0]

    def _condition_data_grad_weight(self):
        return self.__non_trainable_variables.get_variables()[1]

    def assign_weights(self, data):
        self.__non_trainable_variables.get_variables()[0].assign(tensorflow.constant(data[0], dtype=tensorflow.float64))
        self.__non_trainable_variables.get_variables()[1].assign(tensorflow.constant(data[1], dtype=tensorflow.float64))

    def recalculate_weights(self, grads_dict, loss_error):
        max_grad_pde_bc = grads_dict['grad_pde_max_bc']
        max_grad_pde_data = grads_dict['grad_pde_max_data']
        mean_grad_data = grads_dict['grad_data_mean']
        mean_grad_bc = grads_dict['grad_bc_mean']

        self.__non_trainable_variables.get_variables()[1].assign(calculate_wang(
            mean=mean_grad_data,
            max=max_grad_pde_data,
            alpha=self.__alpha,
            eps=self.eps,
            old_value=self.__non_trainable_variables.get_variables()[1]
        ))

        self.__non_trainable_variables.get_variables()[0].assign(calculate_wang(
            mean=mean_grad_bc,
            max=max_grad_pde_bc,
            alpha=self.__alpha,
            eps=self.eps,
            old_value=self.__non_trainable_variables.get_variables()[0]
        ))


class LossSimpleWithWeightGrads(LossSimple):
    def __init__(self, trainable_variables: TrainableVariables,
                 non_trainable_variables: TrainableVariables, with_noise: bool,
                 alpha: float, weight_pde: float = 1, weight_conditions: float = 1,
                 weight_data: float = 1, eps: float = 1e-8):
        super().__init__(
            trainable_variables=trainable_variables,
            non_trainable_variables=non_trainable_variables,
            with_noise=with_noise,
            alpha=alpha,
            weight_pde=weight_pde,
            weight_conditions=weight_conditions,
            weight_data=weight_data,
            eps=eps
        )

    def _pde_grad_weight(self):
        return self.weight_pde

    def _condition_grad_weight(self):
        return super()._condition_grad_weight() * self.weight_conditions

    def _condition_data_grad_weight(self):
        return super()._condition_data_grad_weight() * self.weight_data
