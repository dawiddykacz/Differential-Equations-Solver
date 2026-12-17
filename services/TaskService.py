import json

import numpy
import tensorflow
from tqdm import tqdm
import copy
import pickle
import os

from repositories.TaskRepository import TasksRepository
from objects.space.Space import Space
from objects.TaskData import TaskData
from plots.ChoosePlot import ChoosePlot
from objects.plot.PlotData import PlotData
from objects.functions.error.AbsError import AbsError
from objects.functions.error.PercentError import PercentError
from statistics import mean

_equations_amount = 1


def set_equations_amount(equations_amount: int):
    global _equations_amount
    if equations_amount <= 0:
        raise ValueError("equations_amount must be greater than zero")
    _equations_amount = equations_amount


class TaskService:
    def __init__(self, task_repository: TasksRepository):
        self.__task_repository = task_repository
        import time
        self.__ms = round(time.time() * 1000)
        self.__task_dict = self._load_from_file()
        self.__epochs = 0
        self.__error_messages = []

    def solve(self, epochs: int, multiply_space: int = 10):
        print(f"solving {epochs} epochs")
        all_tasks = self.__task_repository.get_tasks()
        for i in tqdm(range(len(all_tasks))):
            task = all_tasks[i]
            self.__run_task(task, epochs, multiply_space)
        self.__epochs += epochs

    def run_solution(self, equation, epoch, test_space):
        ai_solution = equation.get_solution_function()
        ai_solution.solve(epoch, test_space)

    @staticmethod
    def __zero_array_like(arr):
        if arr is None:
            return None
        return numpy.zeros_like(arr, dtype=numpy.float64)

    def __plot_and_save_series(self, array, equations_amount: int, epoch: int, task: TaskData,
                               save_data: dict, file_name: str, plot_title: str,
                               value_name: str, save_key: str,
                               interval_title: str = None):
        if array is None or len(array) == 0:
            return None
        array = array / equations_amount
        x = numpy.linspace(1, epoch, epoch)
        space = Space([x])
        choose_plot = ChoosePlot(space, array,
                                 self.__get_plot_path(task.get_task_name(), file_name),
                                 PlotData(plot_title, ["epoch", value_name]))
        choose_plot.choose().plot()

        self.plot_convergence_intervals(
            loss_array=array,
            task=task,
            plot_title=interval_title if interval_title is not None else plot_title,
            epoch=epoch,
            value_name=value_name
        )
        self.save_to_data(data=save_data, title=save_key, x=x, y=array)
        return array[-1]

    def __run_task(self, task: TaskData, epoch: int, multiply_space: int):
        save_data = dict()

        equation = task.get_equation()
        plot_title = f"{task.get_plot_title()} epoches: {epoch}"
        test_space = task.get_space_range().split(multiply_space)

        equations = []
        equations_amount = _equations_amount

        for i in range(equations_amount):
            print(f'{i + 1} / {equations_amount}')

            tensorflow.keras.backend.clear_session()

            eq = copy.deepcopy(equation)
            equations.append(eq)
            self.run_solution(eq, epoch, test_space)

        first_sol = equations[0].get_solution_function()
        base_grid = numpy.zeros_like(first_sol.calculate_as_numpy(test_space), dtype=numpy.float64)
        y = base_grid.copy()
        abs_error = base_grid.copy()
        percent_error = base_grid.copy()
        max_error = 0
        avg_error = 0
        min_error = 0

        first_trainable = first_sol.get_trainable_variables_array()
        variables_array = (
            [[0.0 for _ in var_series] for var_series in first_trainable]
            if first_trainable is not None else None
        )
        first_non_trainable = first_sol.get_non_trainable_variables_array()
        non_trainable_variables_array = (
            [[0.0 for _ in var_series] for var_series in first_non_trainable]
            if first_non_trainable is not None else None
        )

        series_getters = {
            'loss': lambda s: s.get_loss_array(),
            'network_stiffness': lambda s: s.get_network_stiffness_array(),
            'loss_pde': lambda s: s.get_loss_pde_array(),
            'loss_conditions': lambda s: s.get_loss_conditions_array(),
            'loss_conditions_data': lambda s: s.get_loss_conditions_data_array(),
            'grad_pde_max_bc': lambda s: s.get_grad_pde_max_bc_array(),
            'grad_pde_max_data': lambda s: s.get_grad_pde_max_data_array(),
            'grad_bc_max': lambda s: s.get_grad_bc_max_array(),
            'grad_data_max': lambda s: s.get_grad_data_max_array(),
            'grad_pde_mean_bc': lambda s: s.get_grad_pde_mean_bc_array(),
            'grad_pde_mean_data': lambda s: s.get_grad_pde_mean_data_array(),
            'grad_data_mean': lambda s: s.get_grad_data_mean_array(),
            'grad_bc_mean': lambda s: s.get_grad_bc_mean_array(),
        }
        series_arrays = {
            key: self.__zero_array_like(getter(first_sol))
            for key, getter in series_getters.items()
        }

        ratio_specs = {
            'grad_ratio_mean_bc': ('grad_pde_mean_bc', 'grad_bc_mean'),
            'grad_ratio_max_bc': ('grad_pde_max_bc', 'grad_bc_max'),
            'grad_ratio_max_to_mean_bc': ('grad_pde_max_bc', 'grad_bc_mean'),
            'grad_ratio_mean_data': ('grad_pde_mean_data', 'grad_data_mean'),
            'grad_ratio_max_data': ('grad_pde_max_data', 'grad_data_max'),
            'grad_ratio_max_to_mean_data': ('grad_pde_max_data', 'grad_data_mean'),
        }
        for ratio_key, (num_key, den_key) in ratio_specs.items():
            series_arrays[ratio_key] = (
                numpy.zeros_like(series_arrays[num_key], dtype=numpy.float64)
                if series_arrays[num_key] is not None and series_arrays[den_key] is not None
                else None
            )

        mean_square_error = self.__zero_array_like(first_sol.get_loss_array())
        exact_solution = equations[0].get_exact_solution()
        exact_y = exact_solution.calculate_as_numpy(test_space) if exact_solution is not None else None

        for eq in equations:
            eq_sol = eq.get_solution_function()
            y += eq_sol.calculate_as_numpy(test_space)

            if variables_array is not None:
                variables_array_temp = eq_sol.get_trainable_variables_array()
                for i in range(len(variables_array)):
                    for j in range(len(variables_array[i])):
                        variables_array[i][j] += variables_array_temp[i][j]

            if non_trainable_variables_array is not None:
                non_trainable_temp = eq_sol.get_non_trainable_variables_array()
                for i in range(len(non_trainable_variables_array)):
                    for j in range(len(non_trainable_variables_array[i])):
                        non_trainable_variables_array[i][j] += non_trainable_temp[i][j]

            eq_series = {key: getter(eq_sol) for key, getter in series_getters.items()}
            for key, arr in eq_series.items():
                if series_arrays[key] is not None and arr is not None:
                    series_arrays[key] += arr

            for ratio_key, (num_key, den_key) in ratio_specs.items():
                if series_arrays[ratio_key] is not None:
                    series_arrays[ratio_key] += self.__safe_ratio(eq_series[num_key], eq_series[den_key])

            if exact_y is not None and mean_square_error is not None:
                y_array = eq_sol.get_y_by_epoch()
                for i in range(len(y_array)):
                    y_final = y_array[i] - exact_y
                    mean_square_error[i] += float(numpy.mean(y_final ** 2))

        y /= equations_amount
        last_metrics = {}

        mse_last = self.__plot_and_save_series(
            array=mean_square_error,
            equations_amount=equations_amount,
            epoch=epoch,
            task=task,
            save_data=save_data,
            file_name="Mean square error",
            plot_title=f"Mean square error {plot_title}",
            interval_title="Mean square error",
            value_name="Mean square error",
            save_key="Mean square error",
        )
        if mse_last is not None:
            last_metrics['last_mean_square_error'] = mse_last

        series_plot_specs = [
            ('loss', "Convergence", "Convergence", None, "loss", "Convergence", 'last_loss'),
            ('network_stiffness', "Network_Stiffness", "Network Stiffness", None, "stiffness", "Network Stiffness",
             'last_network_stiffness'),
            ('loss_pde', "Loss_PDE", "Loss PDE", None, "loss_pde", "loss_pde", 'last_loss_pde'),
            ('loss_conditions', "Loss_Conditions", "Loss Conditions", None, "loss_conditions", "loss_bc",
             'last_loss_conditions'),
            ('loss_conditions_data', "Loss_Conditions_Data", "Loss Conditions Data", None, "loss_conditions_data",
             "loss_data", 'last_loss_conditions_data'),
            ('grad_pde_max_bc', "Grad_PDE_Max_BC", "Grad PDE Max (BC)", "Grad PDE (BC) Max", "grad_pde_max (bc)",
             "grad_pde_max (bc)", 'last_grad_pde_max_bc'),
            ('grad_pde_max_data', "Grad_PDE_Max_Data", "Grad PDE Max (Data)", None, "grad_pde_max_data",
             "grad_pde_max_data", 'last_grad_pde_max_data'),
            ('grad_bc_max', "Grad_BC_Max", "Grad BC Max", None, "grad_bc_max", "grad_bc_max", 'last_grad_bc_max'),
            ('grad_data_max', "Grad_Data_Max", "Grad Data Max", None, "grad_data_max", "grad_data_max",
             'last_grad_data_max'),
            ('grad_pde_mean_bc', "Grad_PDE_Mean_BC", "Grad PDE Mean (BC)", None, "grad_pde_mean_bc",
             "grad_pde_mean_bc", 'last_grad_pde_mean_bc'),
            ('grad_pde_mean_data', "Grad_PDE_Mean_Data", "Grad PDE Mean (Data)", None, "grad_pde_mean_data",
             "grad_pde_mean_data", 'last_grad_pde_mean_data'),
            ('grad_data_mean', "Grad_Data_Mean", "Grad Data Mean", None, "grad_data_mean", "grad_data_mean",
             'last_grad_data_mean'),
            ('grad_bc_mean', "Grad_BC_Mean", "Grad BC Mean", None, "grad_bc_mean", "grad_bc_mean",
             'last_grad_bc_mean'),
            ('grad_ratio_mean_bc', "Grad_Ratio_Mean_BC", "Grad Ratio Mean (PDE vs BC)", None, "grad_ratio_mean_bc",
             "grad_ratio_mean_bc", 'last_grad_ratio_mean_bc'),
            ('grad_ratio_max_bc', "Grad_Ratio_Max_BC", "Grad Ratio Max (PDE vs BC)", None, "grad_ratio_max_bc",
             "grad_ratio_max_bc", 'last_grad_ratio_max_bc'),
            ('grad_ratio_max_to_mean_bc', "Grad_Ratio_Max_To_Mean_BC", "Grad Ratio Max to Mean (PDE vs BC)", None,
             "grad_ratio_max_to_mean_bc", "grad_ratio_max_to_mean_bc", 'last_grad_ratio_max_to_mean_bc'),
            ('grad_ratio_mean_data', "Grad_Ratio_Mean_Data", "Grad Ratio Mean (PDE vs Data)", None,
             "grad_ratio_mean_data", "grad_ratio_mean_data", 'last_grad_ratio_mean_data'),
            ('grad_ratio_max_data', "Grad_Ratio_Max_Data", "Grad Ratio Max (PDE vs Data)", None, "grad_ratio_max_data",
             "grad_ratio_max_data", 'last_grad_ratio_max_data'),
            ('grad_ratio_max_to_mean_data', "Grad_Ratio_Max_To_Mean_Data", "Grad Ratio Max to Mean (PDE vs Data)",
             None, "grad_ratio_max_to_mean_data", "grad_ratio_max_to_mean_data", 'last_grad_ratio_max_to_mean_data'),
        ]

        for key, file_name, title, interval_title, value_name, save_key, last_key in series_plot_specs:
            last_val = self.__plot_and_save_series(
                array=series_arrays[key],
                equations_amount=equations_amount,
                epoch=epoch,
                task=task,
                save_data=save_data,
                file_name=file_name,
                plot_title=title,
                interval_title=interval_title,
                value_name=value_name,
                save_key=save_key,
            )
            if last_val is not None:
                last_metrics[last_key] = last_val

        train_var_data = self.__handle_variables_plot(variables_array=variables_array,
                                                      task=task,
                                                      equations_amount=equations_amount,
                                                      epoch=epoch,
                                                      save_data=save_data,
                                                      plot_title="Trainable variable",
                                                      exact_var=first_sol.get_exact_trainable_variables_array())

        self.__handle_variables_plot(variables_array=non_trainable_variables_array,
                                     task=task,
                                     equations_amount=equations_amount,
                                     epoch=epoch,
                                     save_data=save_data,
                                     plot_title="Non trainable variable")

        choose_plot = ChoosePlot(test_space, y, self.__get_plot_path(task.get_task_name(), "Ai Solution"),
                                 PlotData(f"Ai solution {plot_title}"))
        choose_plot.choose().plot()
        self.save_to_data(data=save_data,
                          title="Ai solution",
                          x=test_space.get_mesh_numpy_array(),
                          y=y)

        train_var_data.update(last_metrics)
        converted_data = {}

        max_percent_error = None
        if exact_solution is not None:
            choose_plot = ChoosePlot(test_space, exact_y,
                                     self.__get_plot_path(task.get_task_name(), "Exact Solution"),
                                     PlotData(f"Exact solution {task.get_plot_title()}"))
            choose_plot.choose().plot()
            exact_y_error = numpy.abs(numpy.max(exact_y))

            labels = []
            d = test_space.get_dimension()
            if d == 1:
                labels = ["x", "Error"]
            if d == 2:
                labels = ["x", "y", "Error"]
            for eq in equations:
                ai_solution = eq.get_solution_function()
                abs_error_function = AbsError(ai_solution, exact_solution)
                eq_abs_error = abs_error_function.calculate(test_space)
                abs_error += eq_abs_error

                percent_error_function = PercentError(ai_solution, exact_solution)
                percent_error_1 = percent_error_function.calculate(test_space)
                if percent_error_1 is None:
                    percent_error = None
                elif percent_error is not None:
                    percent_error += percent_error_1
                max_error += self.__get_max_error(eq_abs_error)
                avg_error += self.__get_avg_error(eq_abs_error)
                min_error += self.__get_min_error(eq_abs_error)

            max_error /= equations_amount
            avg_error /= equations_amount
            min_error /= equations_amount
            abs_error /= equations_amount

            train_var_data['last_max_abs_error'] = float(numpy.max(abs_error))
            choose_plot = ChoosePlot(test_space, abs_error,
                                     self.__get_plot_path(task.get_task_name(), "Absolute error"),
                                     PlotData(f"Absolute error {plot_title}", labels))
            self.save_to_data(data=save_data,
                              title="Absolute error",
                              x=test_space.get_mesh_numpy_array(),
                              y=abs_error)

            choose_plot.choose().plot()
            max_percent_error = numpy.max(abs_error) / exact_y_error * 100
            if percent_error is not None:
                percent_error /= equations_amount
                choose_plot = ChoosePlot(test_space, percent_error,
                                         self.__get_plot_path(task.get_task_name(), "Percent error"),
                                         PlotData(f"Error % {plot_title}",
                                                  ["x", "Error (%)"]))
                choose_plot.choose().plot()
                max_percent_error = numpy.max(percent_error)
                self.save_to_data(data=save_data,
                                  title="Percent error",
                                  x=test_space.get_mesh_numpy_array(),
                                  y=percent_error)
            weight = task.get_weight()
            if weight is not None:
                k = str(weight)
                task_name = task.get_task_name_simple()
                self.__task_dict.setdefault(f'{task_name} (max)', dict())
                self.__task_dict.setdefault(f'{task_name} (min)', dict())
                self.__task_dict.setdefault(f'{task_name} (avg)', dict())

                self.__task_dict[f'{task_name} (max)'][k] = max_error
                self.__task_dict[f'{task_name} (avg)'][k] = avg_error
                self.__task_dict[f'{task_name} (min)'][k] = min_error

                self.save_to_file()
        if max_percent_error is not None:
            error_message = f"{task.get_task_name()} epoches: {epoch} max error ~ {max_percent_error}%"
            self.__error_messages.append(error_message)

        for key, value in train_var_data.items():
            if isinstance(value, tensorflow.Tensor):
                converted_data[key] = float(value.numpy())
            else:
                converted_data[key] = float(value)
        with open(self.__get_plot_path(task.get_task_name(), "data", "yml"), "w", encoding="utf-8") as file:
            json.dump(converted_data, file, ensure_ascii=False, indent=4)

        converted_data = self.make_json_serializable(data=save_data)
        with open(self.__get_plot_path(task.get_task_name(), "save_data", "yml"), "w", encoding="utf-8") as file:
            json.dump(converted_data, file, ensure_ascii=False, indent=4)

    def make_json_serializable(self, data):
        if isinstance(data, dict):
            return {k: self.make_json_serializable(v) for k, v in data.items()}

        if hasattr(data, 'numpy'):
            data = data.numpy()

        if isinstance(data, (numpy.ndarray, numpy.generic)):
            if data.size == 1:
                return float(data)
            else:
                data = data.flatten().tolist()

        if isinstance(data, (list, tuple)):
            flat_list = []
            for item in data:
                processed = self.make_json_serializable(item)
                if isinstance(processed, list):
                    flat_list.extend(processed)
                else:
                    flat_list.append(processed)
            return flat_list

        if isinstance(data, (int, float, str, bool)) or data is None:
            return data
        else:
            return str(data)

    def __handle_variables_plot(self, variables_array, task, equations_amount: int, epoch: int, plot_title: str,
                                save_data: dict, exact_var=None):
        data = dict()
        if variables_array is not None and len(variables_array) > 0:
            for i in range(len(variables_array)):
                for j in range(len(variables_array[i])):
                    variables_array[i][j] /= equations_amount
            space = Space([numpy.linspace(1, epoch, epoch)])
            for i in range(len(variables_array)):
                variable = variables_array[i]

                data[f'variable_{i}_last_value'] = variable[len(variable) - 1]
                choose_plot = ChoosePlot(space, variable,
                                         self.__get_plot_path(task.get_task_name(), f"{plot_title} {i}"),
                                         PlotData(f"{plot_title} {i}", ["epoch", "value"]))
                choose_plot.choose().plot()
                self.plot_convergence_intervals(loss_array=variable, task=task,
                                                plot_title=f"{plot_title} {i}",
                                                epoch=epoch, value_name="value")
                self.save_to_data(data=save_data,
                                  title=f"{plot_title}_variable_{i}_value",
                                  x=numpy.linspace(1, epoch, epoch),
                                  y=variable)

                if exact_var is not None:
                    e_var = exact_var[i]
                    ev = [float(abs(v - e_var)) for v in variable]
                    choose_plot = ChoosePlot(space, ev,
                                             self.__get_plot_path(task.get_task_name(),
                                                                  f"{plot_title} {i} (Absolute error)"),
                                             PlotData(f"{plot_title} {i} (Absolute error)",
                                                      ["epoch", "value"]))
                    choose_plot.choose().plot()
                    self.save_to_data(data=save_data,
                                      title=f"{plot_title}_abs_error_variable_{i}_value",
                                      x=numpy.linspace(1, epoch, epoch),
                                      y=ev)

                    self.plot_convergence_intervals(loss_array=ev, task=task,
                                                    plot_title=f"{plot_title} {i} (Absolute error)",
                                                    epoch=epoch, value_name="value")
                    data[f'variable_{i}_last_abs_error'] = ev[len(ev) - 1]
        return data

    @staticmethod
    def __safe_ratio(numerator, denominator):
        numerator = numpy.asarray(numerator, dtype=numpy.float64)
        denominator = numpy.asarray(denominator, dtype=numpy.float64)
        return numpy.divide(
            numerator,
            denominator,
            out=numpy.zeros_like(numerator, dtype=numpy.float64),
            where=denominator != 0
        )

    def get_error_messages(self):
        return self.__error_messages

    def get_task_dict(self):
        return self.__task_dict

    def __get_max_error(self, arr: []):
        a = []
        for b in arr:
            a.append(max(b))
        return max(a)

    def __get_avg_error(self, arr: []):
        a = []
        for b in arr:
            a.append(mean(b))
        return mean(a)

    def __get_min_error(self, arr: []):
        a = []
        for b in arr:
            a.append(min(b))
        return min(a)

    def save_to_data(self, data: dict, title: str, x, y):
        new_data = dict()
        if len(x) == 2:
            new_data['x1'] = x[0]
            new_data['x2'] = x[1]

        else:
            new_data['x'] = x
        new_data['y'] = y

        data[title] = new_data

    def plot_convergence_intervals(self, loss_array, epoch, task, plot_title, value_name):
        threshold = (loss_array[0] - loss_array[-1]) / 10
        intervals = self.__find_small_change_intervals(loss_array, threshold)
        i = 0

        while threshold > loss_array[-1] and threshold > 1e-15:
            for interval in intervals:
                start = interval[0]
                end = interval[1] if len(interval) >= 2 else epoch

                loss_sub_array = loss_array[start:end]

                space = Space([numpy.linspace(start, end, end - start)])
                plot_path = self.__get_plot_path(task.get_task_name(), f'{plot_title}-{i}')

                choose_plot = ChoosePlot(
                    space,
                    loss_sub_array,
                    plot_path,
                    PlotData(plot_title, ["epoch", value_name])
                )
                choose_plot.choose().plot()

            threshold = threshold / 10
            intervals = self.__find_small_change_intervals(loss_array, threshold)
            i += 1

    def __find_small_change_intervals(self, array, change_threshold):
        intervals = []

        i = 0
        while i < len(array) - 1:
            start = i
            end = len(array) - 1

            if start != 0 and abs(array[start] - array[end]) <= change_threshold:

                if end - start >= 4:
                    intervals.append((start, end))
                    return intervals

            i += 1

        return intervals

    def get_ms(self):
        return self.__ms

    def get_epochs(self):
        return self.__epochs

    def __get_plot_path(self, task_name: str, plot_name: str, format: str = "png"):
        abs_path = os.path.abspath(f'plot/{self.__ms}/{task_name}/{plot_name}.{format}')

        if os.name == 'nt':
            return "\\\\?\\" + abs_path
        return abs_path

    def save_to_file(self):
        with open('save', "wb") as f:
            pickle.dump(self.__task_dict, f)

    def _load_from_file(self) -> dict:
        if os.path.exists('save'):
            with open('save', "rb") as f:
                return pickle.load(f)
        return {}
