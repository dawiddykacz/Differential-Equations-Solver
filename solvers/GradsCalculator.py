import tensorflow

from objects.functions.loss.LossFunction import LossFunction


@tensorflow.function
def calculate_grads(current_loss, loss_pde, loss_conditions, loss_conditions_data, grads_data, grads_pde, grads_bc):
    zero = tensorflow.constant(0.0, dtype=tensorflow.float64)

    grad_pde_list = [tensorflow.reshape(g, [-1]) for g in grads_pde if g is not None]
    grad_bc_list = [tensorflow.reshape(g, [-1]) for g in grads_bc if g is not None]
    grad_data_list = [tensorflow.reshape(g, [-1]) for g in grads_data if g is not None]

    grad_pde_max = LossFunction.max_abs_grads(grad_pde_list)
    grad_pde_mean = LossFunction.mean_abs_grads(grad_pde_list)

    grad_bc_max = LossFunction.max_abs_grads(grad_bc_list)
    grad_bc_mean = LossFunction.mean_abs_grads(grad_bc_list)

    grad_data_max = LossFunction.max_abs_grads(grad_data_list)
    grad_data_mean = LossFunction.mean_abs_grads(grad_data_list)

    has_bc = len(grad_bc_list) > 0
    has_data = len(grad_data_list) > 0

    return {
        'loss': current_loss,
        'loss_pde': loss_pde,
        'loss_conditions': loss_conditions,
        'loss_conditions_data': loss_conditions_data,
        'grad_pde_max_bc': grad_pde_max if has_bc else zero,
        'grad_pde_max_data': grad_pde_max if has_data else zero,
        'grad_bc_max': grad_bc_max,
        'grad_data_max': grad_data_max,
        'grad_pde_mean_bc': grad_pde_mean if has_bc else zero,
        'grad_pde_mean_data': grad_pde_mean if has_data else zero,
        'grad_data_mean': grad_data_mean,
        'grad_bc_mean': grad_bc_mean,
    }
