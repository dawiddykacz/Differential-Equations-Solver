import math

from objects.functions.Function import Function
import tensorflow
import numpy


class LossFunction(Function):
    def calculate(self, function, *x):
        y = (self._left_side_of_the_equation(function, *x) - self._right_side_of_the_equation(function, *x)
             + self._condition_in_loss(function, *x))
        conditions = self._condition(function, *x)
        conditions_data = self._condition_data(function, *x)

        y = tensorflow.reduce_mean(tensorflow.square(y))
        loss = abs(self._pde_weight()) * y + self._add_condition()
        if conditions is not None:
            if isinstance(conditions, (list, tuple)):
                # Suma srednich po brzegach jak w Helmholtz2D_model_tf.py (linie 99-103)
                conditions = tensorflow.add_n([
                    tensorflow.reduce_mean(tensorflow.square(c)) for c in conditions
                ])
            else:
                conditions = tensorflow.reduce_mean(tensorflow.square(conditions))
            loss += abs(self._condition_weight()) * conditions
        else:
            conditions = 0.0

        if conditions_data is not None:
            conditions_data = tensorflow.reduce_mean(tensorflow.square(conditions_data))
            loss += abs(self._condition_data_weight()) * conditions_data
        else:
            conditions_data = 0.0

        return {'loss': loss,
                'loss_pde': abs(self._pde_grad_weight()) * y,
                'conditions': abs(self._condition_grad_weight()) * conditions,
                'conditions_data': abs(self._condition_data_grad_weight()) * conditions_data
                }

    def _left_side_of_the_equation(self, function, *x):
        return 0

    def _right_side_of_the_equation(self, function, *x):
        return 0

    def _condition_in_loss(self, function, *x):
        return 0

    def _condition(self, function, *x):
        return None

    def _condition_data(self, function, *x):
        return None

    def _add_condition(self):
        return 0

    def _condition_weight(self):
        return 1

    def _condition_grad_weight(self):
        return 1

    def _pde_weight(self):
        return 1

    def _pde_grad_weight(self):
        return 1

    def _condition_data_weight(self):
        return 1

    def _condition_data_grad_weight(self):
        return 1

    def recalculate_weights(self, grads_dict, loss_error):
        return

    def assign_weights(self, data):
        return

    @staticmethod
    @tensorflow.function
    def max_abs_grads(grad):
        valid_grads = [g for g in grad if g is not None]

        if not valid_grads:
            return tensorflow.constant(0.0, dtype=tensorflow.float64)

        max_values = [tensorflow.reduce_max(tensorflow.abs(g)) for g in valid_grads]
        return tensorflow.reduce_max(tensorflow.stack(max_values))

    @staticmethod
    @tensorflow.function
    def mean_abs_grads(grad):
        valid_grads = [g for g in grad if g is not None]

        if not valid_grads:
            return tensorflow.constant(0.0, dtype=tensorflow.float64)

        max_values = [tensorflow.reduce_mean(tensorflow.abs(g)) for g in valid_grads]
        return tensorflow.reduce_mean(tensorflow.stack(max_values))
