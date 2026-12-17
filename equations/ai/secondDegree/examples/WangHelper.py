import tensorflow

zero_constant = tensorflow.constant(0.0, dtype=tensorflow.float64)


def calculate_new_wang(mean, max, eps=zero_constant, old_value=zero_constant):
    mean = tensorflow.cast(mean, tensorflow.float64)
    max = tensorflow.cast(max, tensorflow.float64)
    eps = tensorflow.cast(eps, tensorflow.float64)
    old_value = tensorflow.cast(old_value, tensorflow.float64)

    denominator = mean + eps
    return tensorflow.cond(
        tensorflow.not_equal(denominator, zero_constant),
        lambda: max / denominator,
        lambda: old_value
    )


def calculate_wang(mean, max, eps, alpha, old_value):
    old_value = tensorflow.cast(old_value, tensorflow.float64)
    alpha = tensorflow.cast(alpha, tensorflow.float64)
    w = calculate_new_wang(mean, max, eps, old_value)
    return (1.0 - alpha) * old_value + alpha * w
