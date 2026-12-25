import copy
import tensorflow
from objects.TrainableVariables import TrainableVariables
from solvers.GradsCalculator import calculate_grads


class WangModel(tensorflow.keras.Model):
    def __init__(self, loss, trainable_variables: TrainableVariables, layers_Z, hidden_dim=10,
                 activation: str = "sigmoid", optimizer=None):
        super(WangModel, self).__init__()

        self.hidden_dim = hidden_dim
        self.activation = activation

        self.encoder_U = tensorflow.keras.layers.Dense(
            units=hidden_dim,
            activation=activation,
            kernel_initializer='glorot_uniform',
            bias_initializer='glorot_uniform',
            dtype='float64'
        )
        self.encoder_V = tensorflow.keras.layers.Dense(
            units=hidden_dim,
            activation=activation,
            kernel_initializer='glorot_uniform',
            bias_initializer='glorot_uniform',
            dtype='float64'
        )

        self.layer_H1 = tensorflow.keras.layers.Dense(
            units=hidden_dim,
            activation=activation,
            kernel_initializer='glorot_uniform',
            dtype='float64'
        )

        self.layers_Z = layers_Z

        self.out_dense = tensorflow.keras.layers.Dense(
            units=1,
            activation='linear',
            kernel_initializer='glorot_uniform',
            dtype='float64'
        )

        self._loss = loss
        self._custom_trainable_variables = trainable_variables
        self.optimizer = optimizer

    def call(self, inputs):
        U = self.encoder_U(inputs)
        V = self.encoder_V(inputs)

        H = self.layer_H1(inputs)

        for layer_z in self.layers_Z:
            Z = layer_z(H)
            H = (1.0 - Z) * U + Z * V

        output = self.out_dense(H)
        return output

    @tensorflow.function
    def train_step(self, data=None):
        with tensorflow.GradientTape(persistent=True) as tape:
            loss = self._loss()
            current_loss = loss['loss']

            loss_pde = tensorflow.convert_to_tensor(loss['loss_pde'], dtype=tensorflow.float64)
            conditions = tensorflow.convert_to_tensor(loss['conditions'], dtype=tensorflow.float64)
            conditions_data = tensorflow.convert_to_tensor(loss['conditions_data'], dtype=tensorflow.float64)

        variables_to_train = self.trainable_variables + self._custom_trainable_variables.get_variables()

        grads = tape.gradient(current_loss, variables_to_train)

        layers = [self.encoder_U, self.encoder_V, self.layer_H1] + list(self.layers_Z) + [self.out_dense]
        kernels = [layer.kernel for layer in layers if hasattr(layer, 'kernel')]

        grads_data = tape.gradient(conditions_data, kernels)
        grads_pde = tape.gradient(loss_pde, kernels)
        grads_bc = tape.gradient(conditions, kernels)
        del tape

        self.optimizer.apply_gradients(zip(grads, variables_to_train))

        return calculate_grads(current_loss=current_loss,
                               loss_pde=loss_pde,
                               loss_conditions=conditions,
                               loss_conditions_data=conditions_data,
                               grads_pde=grads_pde,
                               grads_bc=grads_bc,
                               grads_data=grads_data)

    @tensorflow.function
    def estimate_stiffness(self, num_iters=3):
        """
        Zoptymalizowana estymacja największej wartości własnej Hessjanu.
        Forward pass i pierwsza pochodna są liczone tylko RAZ.
        """
        variables_to_track = self.trainable_variables + self._custom_trainable_variables.get_variables()

        # Inicjalizacja losowego wektora v
        v_list = [tensorflow.random.normal(shape=w.shape, dtype=tensorflow.float64) for w in variables_to_track]

        # =========================================================
        # OPTYMALIZACJA 1: Liczymy stratę i 1. gradient TYLKO RAZ!
        # =========================================================
        loss_dict = self._loss()
        total_loss = loss_dict['loss']
        grads = tensorflow.gradients(total_loss, variables_to_track)

        for _ in range(num_iters):
            # Normalizacja wektora
            norm = tensorflow.sqrt(tensorflow.add_n([tensorflow.reduce_sum(tensorflow.square(v)) for v in v_list]))
            v_list = [v / norm for v in v_list]

            # =========================================================
            # OPTYMALIZACJA 2: Zatrzymujemy śledzenie gradientu dla v
            # Gwarantuje to, że TF nie będzie liczył pochodnych "wstecz przez pętlę"
            # =========================================================
            v_list_stopped = [tensorflow.stop_gradient(v) for v in v_list]

            # Iloczyn skalarny z wektorem v (używa już policzonego 'grads')
            grad_v_dot = tensorflow.add_n([
                tensorflow.reduce_sum(g * v) for g, v in zip(grads, v_list_stopped) if g is not None
            ])

            # Druga pochodna (tylko to musi się liczyć w pętli)
            Hv_list = tensorflow.gradients(grad_v_dot, variables_to_track)

            # Filtrowanie None
            v_list = [hv if hv is not None else tensorflow.zeros_like(v) for hv, v in zip(Hv_list, v_list_stopped)]

        # --- Faza końcowa: Wyliczenie dokładnej wartości (Iloraz Rayleigha) ---
        norm = tensorflow.sqrt(tensorflow.add_n([tensorflow.reduce_sum(tensorflow.square(v)) for v in v_list]))
        v_list_normalized = [v / norm for v in v_list]
        v_list_normalized_stopped = [tensorflow.stop_gradient(v) for v in v_list_normalized]

        # Znów korzystamy z wyliczonego wcześniej 'grads'
        grad_v_dot = tensorflow.add_n([
            tensorflow.reduce_sum(g * v) for g, v in zip(grads, v_list_normalized_stopped) if g is not None
        ])

        Hv_final = tensorflow.gradients(grad_v_dot, variables_to_track)
        Hv_final = [hv if hv is not None else tensorflow.zeros_like(v) for hv, v in
                    zip(Hv_final, v_list_normalized_stopped)]

        lambda_max = tensorflow.add_n([tensorflow.reduce_sum(v * Hv) for v, Hv in zip(v_list_normalized, Hv_final)])
        return lambda_max

    def __deepcopy__(self, memo):
        cloned_layers_Z = [
            layer.__class__.from_config(layer.get_config())
            for layer in self.layers_Z
        ]
        new_model = WangModel(
            loss=copy.deepcopy(self._loss, memo),
            trainable_variables=copy.deepcopy(self._custom_trainable_variables, memo),
            hidden_dim=self.hidden_dim,
            layers_Z=cloned_layers_Z,
            activation=self.activation,
            optimizer=copy.deepcopy(self.optimizer, memo)
        )

        memo[id(self)] = new_model
        return new_model
