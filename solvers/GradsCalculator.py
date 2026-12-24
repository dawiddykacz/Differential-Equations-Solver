import tensorflow

from equations.ai.secondDegree.examples.WangHelper import calculate_new_wang
from objects.functions.loss.LossFunction import LossFunction


@tensorflow.function
def calculate_grads(current_loss, loss_pde, loss_conditions, loss_conditions_data, grads_data, grads_pde, grads_bc):
    grad_pde_max_bc = tensorflow.constant(0, dtype=tensorflow.float64)
    grad_pde_max_data = tensorflow.constant(0, dtype=tensorflow.float64)
    grad_bc_max = tensorflow.constant(0, dtype=tensorflow.float64)
    grad_data_max = tensorflow.constant(0, dtype=tensorflow.float64)
    grad_pde_mean_bc = tensorflow.constant(0, dtype=tensorflow.float64)
    grad_pde_mean_data = tensorflow.constant(0, dtype=tensorflow.float64)
    grad_data_mean = tensorflow.constant(0, dtype=tensorflow.float64)
    grad_bc_mean = tensorflow.constant(0, dtype=tensorflow.float64)

    # Globalne agregaty zgodne z kodem Wanga (Helmholtz2D_model_tf.py linie 139-148):
    # max_grad_res = max_i(max(|g_pde[i]|))
    # mean_grad_bc = mean_i(mean(|g_bc[i]|))
    # mean_grad_data = mean_i(mean(|g_data[i]|))
    pde_max_list = []
    pde_mean_list = []
    bc_max_list = []
    bc_mean_list = []
    data_max_list = []
    data_mean_list = []

    for g_data, g_pde, g_bc in zip(grads_data, grads_pde, grads_bc):
        if g_pde is not None:
            grad_pde_list = [tensorflow.reshape(g_pde, [-1])]
            pde_max_list.append(LossFunction.max_abs_grads(grad_pde_list))
            pde_mean_list.append(LossFunction.mean_abs_grads(grad_pde_list))

        if g_bc is not None:
            grad_bc_list = [tensorflow.reshape(g_bc, [-1])]
            bc_max_list.append(LossFunction.max_abs_grads(grad_bc_list))
            bc_mean_list.append(LossFunction.mean_abs_grads(grad_bc_list))

        if g_data is not None:
            grad_data_list = [tensorflow.reshape(g_data, [-1])]
            data_max_list.append(LossFunction.max_abs_grads(grad_data_list))
            data_mean_list.append(LossFunction.mean_abs_grads(grad_data_list))

    global_pde_max = tensorflow.reduce_max(tensorflow.stack(pde_max_list)) if pde_max_list else tensorflow.constant(0, dtype=tensorflow.float64)
    global_pde_mean = tensorflow.reduce_mean(tensorflow.stack(pde_mean_list)) if pde_mean_list else tensorflow.constant(0, dtype=tensorflow.float64)

    if bc_mean_list:
        grad_pde_max_bc = global_pde_max
        grad_pde_mean_bc = global_pde_mean
        grad_bc_max = tensorflow.reduce_max(tensorflow.stack(bc_max_list))
        grad_bc_mean = tensorflow.reduce_mean(tensorflow.stack(bc_mean_list))

    if data_mean_list:
        grad_pde_max_data = global_pde_max
        grad_pde_mean_data = global_pde_mean
        grad_data_max = tensorflow.reduce_max(tensorflow.stack(data_max_list))
        grad_data_mean = tensorflow.reduce_mean(tensorflow.stack(data_mean_list))

    return {
        'loss': current_loss,
        'loss_pde': loss_pde,
        'loss_conditions': loss_conditions,
        'loss_conditions_data': loss_conditions_data,
        'grad_pde_max_bc': grad_pde_max_bc,
        'grad_pde_max_data': grad_pde_max_data,
        'grad_bc_max': grad_bc_max,
        'grad_data_max': grad_data_max,
        'grad_pde_mean_bc': grad_pde_mean_bc,
        'grad_pde_mean_data': grad_pde_mean_data,
        'grad_data_mean': grad_data_mean,
        'grad_bc_mean': grad_bc_mean,
    }
