import tensorflow


class Range:
    def __init__(self, start, end, step=None):
        if start >= end:
            raise ValueError("start must be less than end")
        self.start = start
        self.end = end
        self.step = step


class WangParams:
    def __init__(self, hidden_dim: int = 10, activation_function: str='sigmoid'):
        self.hidden_dim = hidden_dim
        self.activation_function = activation_function


class ModelWithOptimizationConfiguration:
    def __init__(self, number_of_layers_range: Range = None, units_range: Range = None,
                 activations_functions: [str] = None, number_of_trials: int = 40, epochs: int = 500):
        self.number_of_layers_range = number_of_layers_range if number_of_layers_range is not None else Range(
            start=1,
            end=5,
        )
        self.units_range = units_range if units_range is not None else Range(
            start=1,
            end=100,
            step=10
        )
        self.activations_functions = activations_functions if activations_functions is not None \
            else ['tanh', 'sigmoid', 'swish']
        self.number_of_trials = number_of_trials
        self.epochs = epochs


class ModelConfiguration:
    __instance = None

    def __new__(cls, *args, **kwargs):
        if cls.__instance is None:
            cls.__instance = super(ModelConfiguration, cls).__new__(cls)
        return cls.__instance

    def __init__(self):
        if not hasattr(self, '_initialized'):
            self.dense_list = [
                tensorflow.keras.layers.Dense(units=10, activation='sigmoid', dtype='float64')
            ]
            self.model_with_optimization = None
            self.wang_configuration = None
            self._initialized = True
            self.optimize_condition_weight = False
            # Ustawienia zgodne z kodem Wanga (Helmholtz2D_model_tf.py)
            self.use_lr_decay = True
            self.lr_decay_steps = 1000
            self.lr_decay_rate = 0.9
            self.use_input_normalization = True
            self.use_wang_sampling = True
            self.batch_size = 128
            self.track_stiffness = False

    def configure(self, dense_list=None, model_with_optimization=None, wang_configuration=None,
                  optimize_condition_weight=False, use_lr_decay=True,
                  use_input_normalization=True, use_wang_sampling=True,
                  batch_size=128, track_stiffness=False):
        self.dense_list = dense_list if dense_list is not None else self.dense_list
        self.model_with_optimization = model_with_optimization if model_with_optimization is not None \
            else self.model_with_optimization
        self.wang_configuration = wang_configuration
        self.optimize_condition_weight = optimize_condition_weight
        self.use_lr_decay = use_lr_decay
        self.use_input_normalization = use_input_normalization
        self.use_wang_sampling = use_wang_sampling
        self.batch_size = batch_size
        self.track_stiffness = track_stiffness

    def can_optimize(self):
        return self.model_with_optimization is not None

    def get_optimizer(self, learning_rate: float):
        if self.use_lr_decay:
            lr_schedule = tensorflow.keras.optimizers.schedules.ExponentialDecay(
                initial_learning_rate=learning_rate,
                decay_steps=self.lr_decay_steps,
                decay_rate=self.lr_decay_rate,
                staircase=False
            )
            return tensorflow.keras.optimizers.Adam(learning_rate=lr_schedule)
        return tensorflow.keras.optimizers.Adam(learning_rate=learning_rate)
