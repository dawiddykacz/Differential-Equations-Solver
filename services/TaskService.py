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
        raise "equations_amount must be greater than zero"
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

        y = copy.deepcopy(equations[0].get_solution_function().calculate_as_numpy(test_space)) * 0
        abs_error = copy.deepcopy(equations[0].get_solution_function().calculate_as_numpy(test_space)) * 0
        max_error = 0
        avg_error = 0
        min_error = 0
        percent_error = copy.deepcopy(equations[0].get_solution_function().calculate_as_numpy(test_space)) * 0

        variables_array = copy.deepcopy(equations[0].get_solution_function().get_trainable_variables_array())
        for i in range(len(variables_array)):
            for j in range(len(variables_array[i])):
                variables_array[i][j] = 0

        non_trainable_variables_array = copy.deepcopy(
            equations[0].get_solution_function().get_non_trainable_variables_array())
        for i in range(len(non_trainable_variables_array)):
            for j in range(len(non_trainable_variables_array[i])):
                non_trainable_variables_array[i][j] = 0

        loss_array = copy.deepcopy(equations[0].get_solution_function().get_loss_array())
        if loss_array is not None:
            for i in range(len(loss_array)):
                loss_array[i] = 0

        network_stiffness_array = copy.deepcopy(equations[0].get_solution_function().get_network_stiffness_array())
        if network_stiffness_array is not None:
            for i in range(len(network_stiffness_array)):
                network_stiffness_array[i] = 0

        loss_pde_array = copy.deepcopy(equations[0].get_solution_function().get_loss_pde_array())
        if loss_pde_array is not None:
            for i in range(len(loss_pde_array)):
                loss_pde_array[i] = 0

        loss_conditions_array = copy.deepcopy(equations[0].get_solution_function().get_loss_conditions_array())
        if loss_conditions_array is not None:
            for i in range(len(loss_conditions_array)):
                loss_conditions_array[i] = 0

        loss_conditions_data_array = copy.deepcopy(
            equations[0].get_solution_function().get_loss_conditions_data_array())
        if loss_conditions_data_array is not None:
            for i in range(len(loss_conditions_data_array)):
                loss_conditions_data_array[i] = 0

        grad_pde_max_bc_array = copy.deepcopy(equations[0].get_solution_function().get_grad_pde_max_bc_array())
        if grad_pde_max_bc_array is not None:
            for i in range(len(grad_pde_max_bc_array)):
                grad_pde_max_bc_array[i] = 0
        grad_pde_max_data_array = copy.deepcopy(equations[0].get_solution_function().get_grad_pde_max_data_array())
        if grad_pde_max_data_array is not None:
            for i in range(len(grad_pde_max_data_array)):
                grad_pde_max_data_array[i] = 0

        grad_bc_max_array = copy.deepcopy(equations[0].get_solution_function().get_grad_bc_max_array())
        if grad_bc_max_array is not None:
            for i in range(len(grad_bc_max_array)):
                grad_bc_max_array[i] = 0

        grad_data_max_array = copy.deepcopy(equations[0].get_solution_function().get_grad_data_max_array())
        if grad_data_max_array is not None:
            for i in range(len(grad_data_max_array)):
                grad_data_max_array[i] = 0

        grad_pde_mean_bc_array = copy.deepcopy(equations[0].get_solution_function().get_grad_pde_mean_bc_array())
        if grad_pde_mean_bc_array is not None:
            for i in range(len(grad_pde_mean_bc_array)):
                grad_pde_mean_bc_array[i] = 0
        grad_pde_mean_data_array = copy.deepcopy(equations[0].get_solution_function().get_grad_pde_mean_data_array())
        if grad_pde_mean_data_array is not None:
            for i in range(len(grad_pde_mean_data_array)):
                grad_pde_mean_data_array[i] = 0

        grad_data_mean_array = copy.deepcopy(equations[0].get_solution_function().get_grad_data_mean_array())
        if grad_data_mean_array is not None:
            for i in range(len(grad_data_mean_array)):
                grad_data_mean_array[i] = 0

        grad_bc_mean_array = copy.deepcopy(equations[0].get_solution_function().get_grad_bc_mean_array())
        if grad_bc_mean_array is not None:
            for i in range(len(grad_bc_mean_array)):
                grad_bc_mean_array[i] = 0

        grad_ratio_mean_bc_array = numpy.zeros_like(grad_pde_mean_bc_array, dtype=numpy.float64) \
            if grad_pde_mean_bc_array is not None and grad_bc_mean_array is not None else None
        grad_ratio_max_bc_array = numpy.zeros_like(grad_pde_max_bc_array, dtype=numpy.float64) \
            if grad_pde_max_bc_array is not None and grad_bc_max_array is not None else None
        grad_ratio_max_to_mean_bc_array = numpy.zeros_like(grad_pde_max_bc_array, dtype=numpy.float64) \
            if grad_pde_max_bc_array is not None and grad_bc_mean_array is not None else None

        grad_ratio_mean_data_array = numpy.zeros_like(grad_pde_mean_data_array, dtype=numpy.float64) \
            if grad_pde_mean_data_array is not None and grad_data_mean_array is not None else None
        grad_ratio_max_data_array = numpy.zeros_like(grad_pde_max_data_array, dtype=numpy.float64) \
            if grad_pde_max_data_array is not None and grad_data_max_array is not None else None
        grad_ratio_max_to_mean_data_array = numpy.zeros_like(grad_pde_max_data_array, dtype=numpy.float64) \
            if grad_pde_max_data_array is not None and grad_data_mean_array is not None else None

        mean_square_error = copy.deepcopy(equations[0].get_solution_function().get_loss_array())
        for i in range(len(mean_square_error)):
            mean_square_error[i] = 0

        for eq in equations:
            y += eq.get_solution_function().calculate_as_numpy(test_space)

            if variables_array is not None:
                variables_array_temp = copy.deepcopy(eq.get_solution_function().get_trainable_variables_array())
                for i in range(len(variables_array)):
                    for j in range(len(variables_array[i])):
                        variables_array[i][j] += variables_array_temp[i][j]
            if non_trainable_variables_array is not None:
                variables_array_temp = copy.deepcopy(eq.get_solution_function().get_non_trainable_variables_array())
                for i in range(len(non_trainable_variables_array)):
                    for j in range(len(non_trainable_variables_array[i])):
                        non_trainable_variables_array[i][j] += variables_array_temp[i][j]

            if loss_array is not None:
                loss_array += copy.deepcopy(eq.get_solution_function().get_loss_array())

            if network_stiffness_array is not None:
                network_stiffness_array += copy.deepcopy(eq.get_solution_function().get_network_stiffness_array())

            if loss_pde_array is not None:
                loss_pde_array += copy.deepcopy(eq.get_solution_function().get_loss_pde_array())

            if loss_conditions_array is not None:
                loss_conditions_array += copy.deepcopy(eq.get_solution_function().get_loss_conditions_array())

            if loss_conditions_data_array is not None:
                loss_conditions_data_array += copy.deepcopy(eq.get_solution_function().get_loss_conditions_data_array())

            if grad_pde_max_bc_array is not None:
                grad_pde_max_bc_array += copy.deepcopy(eq.get_solution_function().get_grad_pde_max_bc_array())
            if grad_pde_max_data_array is not None:
                grad_pde_max_data_array += copy.deepcopy(eq.get_solution_function().get_grad_pde_max_data_array())

            if grad_bc_max_array is not None:
                grad_bc_max_array += copy.deepcopy(eq.get_solution_function().get_grad_bc_max_array())

            if grad_data_max_array is not None:
                grad_data_max_array += copy.deepcopy(eq.get_solution_function().get_grad_data_max_array())

            if grad_pde_mean_bc_array is not None:
                grad_pde_mean_bc_array += copy.deepcopy(eq.get_solution_function().get_grad_pde_mean_bc_array())
            if grad_pde_mean_data_array is not None:
                grad_pde_mean_data_array += copy.deepcopy(eq.get_solution_function().get_grad_pde_mean_data_array())

            if grad_data_mean_array is not None:
                grad_data_mean_array += copy.deepcopy(eq.get_solution_function().get_grad_data_mean_array())

            if grad_bc_mean_array is not None:
                grad_bc_mean_array += copy.deepcopy(eq.get_solution_function().get_grad_bc_mean_array())

            eq_sol = eq.get_solution_function()
            if grad_ratio_mean_bc_array is not None:
                grad_ratio_mean_bc_array += self.__safe_ratio(
                    eq_sol.get_grad_pde_mean_bc_array(),
                    eq_sol.get_grad_bc_mean_array()
                )
            if grad_ratio_max_bc_array is not None:
                grad_ratio_max_bc_array += self.__safe_ratio(
                    eq_sol.get_grad_pde_max_bc_array(),
                    eq_sol.get_grad_bc_max_array()
                )
            if grad_ratio_max_to_mean_bc_array is not None:
                grad_ratio_max_to_mean_bc_array += self.__safe_ratio(
                    eq_sol.get_grad_pde_max_bc_array(),
                    eq_sol.get_grad_bc_mean_array()
                )
            if grad_ratio_mean_data_array is not None:
                grad_ratio_mean_data_array += self.__safe_ratio(
                    eq_sol.get_grad_pde_mean_data_array(),
                    eq_sol.get_grad_data_mean_array()
                )
            if grad_ratio_max_data_array is not None:
                grad_ratio_max_data_array += self.__safe_ratio(
                    eq_sol.get_grad_pde_max_data_array(),
                    eq_sol.get_grad_data_max_array()
                )
            if grad_ratio_max_to_mean_data_array is not None:
                grad_ratio_max_to_mean_data_array += self.__safe_ratio(
                    eq_sol.get_grad_pde_max_data_array(),
                    eq_sol.get_grad_data_mean_array()
                )

            exact_solution = equations[0].get_exact_solution()
            if exact_solution is not None:
                y_array = copy.deepcopy(equations[0].get_solution_function().get_y_by_epoch())
                for i in range(len(y_array)):
                    ya = y_array[i]
                    exact_y = exact_solution.calculate_as_numpy(test_space)
                    y_final = ya - exact_y

                    mean_err = tensorflow.reduce_mean(y_final ** 2)
                    mean_square_error[i] = mean_square_error[i] + mean_err

        y /= equations_amount
        mean_square_error /= equations_amount
        space = Space([numpy.linspace(1, epoch, epoch)])
        choose_plot = ChoosePlot(space, mean_square_error,
                                 self.__get_plot_path(task.get_task_name(), f"Mean square error"),
                                 PlotData(f"Mean square error {plot_title}", ["epoch", "Mean square error"]))
        choose_plot.choose().plot()
        self.save_to_data(data=save_data,
                          title="Mean square error",
                          x=numpy.linspace(1, epoch, epoch),
                          y=mean_square_error)

        self.plot_convergence_intervals(loss_array=mean_square_error, task=task, plot_title="Mean square error",
                                        epoch=epoch, value_name="Mean square error")

        if loss_array is not None and len(loss_array) > 0:
            loss_array /= equations_amount
            space = Space([numpy.linspace(1, epoch, epoch)])
            choose_plot = ChoosePlot(space, loss_array,
                                     self.__get_plot_path(task.get_task_name(), "Convergence"),
                                     PlotData("Convergence", ["epoch", "loss"]))
            choose_plot.choose().plot()

            self.plot_convergence_intervals(loss_array=loss_array, task=task, plot_title="Convergence", epoch=epoch,
                                            value_name="loss")
            self.save_to_data(data=save_data,
                              title="Convergence",
                              x=numpy.linspace(1, epoch, epoch),
                              y=loss_array)

        if network_stiffness_array is not None and len(network_stiffness_array) > 0:
            network_stiffness_array /= equations_amount
            space = Space([numpy.linspace(1, epoch, epoch)])
            choose_plot = ChoosePlot(space, network_stiffness_array,
                                     self.__get_plot_path(task.get_task_name(), "Network_Stiffness"),
                                     PlotData("Network Stiffness", ["epoch", "stiffness"]))
            choose_plot.choose().plot()

            self.plot_convergence_intervals(loss_array=network_stiffness_array, task=task,
                                            plot_title="Network Stiffness", epoch=epoch,
                                            value_name="stiffness")
            self.save_to_data(data=save_data,
                              title="Network Stiffness",
                              x=numpy.linspace(1, epoch, epoch),
                              y=network_stiffness_array)

        if loss_pde_array is not None and len(loss_pde_array) > 0:
            loss_pde_array /= equations_amount
            space = Space([numpy.linspace(1, epoch, epoch)])
            choose_plot = ChoosePlot(space, loss_pde_array,
                                     self.__get_plot_path(task.get_task_name(), "Loss_PDE"),
                                     PlotData("Loss PDE", ["epoch", "loss_pde"]))
            choose_plot.choose().plot()

            self.plot_convergence_intervals(loss_array=loss_pde_array, task=task, plot_title="Loss PDE", epoch=epoch,
                                            value_name="loss_pde")
            self.save_to_data(data=save_data,
                              title="loss_pde",
                              x=numpy.linspace(1, epoch, epoch),
                              y=loss_pde_array)

        if loss_conditions_array is not None and len(loss_conditions_array) > 0:
            loss_conditions_array /= equations_amount
            space = Space([numpy.linspace(1, epoch, epoch)])
            choose_plot = ChoosePlot(space, loss_conditions_array,
                                     self.__get_plot_path(task.get_task_name(), "Loss_Conditions"),
                                     PlotData("Loss Conditions", ["epoch", "loss_conditions"]))
            choose_plot.choose().plot()
            self.save_to_data(data=save_data,
                              title="loss_bc",
                              x=numpy.linspace(1, epoch, epoch),
                              y=loss_conditions_array)

            self.plot_convergence_intervals(loss_array=loss_conditions_array, task=task, plot_title="Loss Conditions",
                                            epoch=epoch,
                                            value_name="loss_conditions")

        if loss_conditions_data_array is not None and len(loss_conditions_data_array) > 0:
            loss_conditions_data_array /= equations_amount
            space = Space([numpy.linspace(1, epoch, epoch)])
            choose_plot = ChoosePlot(space, loss_conditions_data_array,
                                     self.__get_plot_path(task.get_task_name(), "Loss_Conditions_Data"),
                                     PlotData("Loss Conditions Data", ["epoch", "loss_conditions_data"]))
            choose_plot.choose().plot()

            self.plot_convergence_intervals(loss_array=loss_conditions_data_array, task=task,
                                            plot_title="Loss Conditions Data", epoch=epoch,
                                            value_name="loss_conditions_data")
            self.save_to_data(data=save_data,
                              title="loss_data",
                              x=numpy.linspace(1, epoch, epoch),
                              y=loss_conditions_data_array)

        if grad_pde_max_bc_array is not None and len(grad_pde_max_bc_array) > 0:
            grad_pde_max_bc_array /= equations_amount
            space = Space([numpy.linspace(1, epoch, epoch)])
            choose_plot = ChoosePlot(space, grad_pde_max_bc_array,
                                     self.__get_plot_path(task.get_task_name(), "Grad_PDE_Max_BC"),
                                     PlotData("Grad PDE Max (BC)", ["epoch", "grad_pde_max (bc)"]))
            choose_plot.choose().plot()

            self.plot_convergence_intervals(loss_array=grad_pde_max_bc_array, task=task, plot_title="Grad PDE (BC) Max",
                                            epoch=epoch,
                                            value_name="grad_pde_max (bc)")
            self.save_to_data(data=save_data,
                              title="grad_pde_max (bc)",
                              x=numpy.linspace(1, epoch, epoch),
                              y=grad_pde_max_bc_array)
        if grad_pde_max_data_array is not None and len(grad_pde_max_data_array) > 0:
            grad_pde_max_data_array /= equations_amount
            space = Space([numpy.linspace(1, epoch, epoch)])
            choose_plot = ChoosePlot(space, grad_pde_max_data_array,
                                     self.__get_plot_path(task.get_task_name(), "Grad_PDE_Max_Data"),
                                     PlotData("Grad PDE Max (Data)", ["epoch", "grad_pde_max_data"]))
            choose_plot.choose().plot()

            self.plot_convergence_intervals(loss_array=grad_pde_max_data_array, task=task,
                                            plot_title="Grad PDE Max (Data)",
                                            epoch=epoch,
                                            value_name="grad_pde_max_data")
            self.save_to_data(data=save_data,
                              title="grad_pde_max_data",
                              x=numpy.linspace(1, epoch, epoch),
                              y=grad_pde_max_data_array)

        if grad_bc_max_array is not None and len(grad_bc_max_array) > 0:
            grad_bc_max_array /= equations_amount
            space = Space([numpy.linspace(1, epoch, epoch)])
            choose_plot = ChoosePlot(space, grad_bc_max_array,
                                     self.__get_plot_path(task.get_task_name(), "Grad_BC_Max"),
                                     PlotData("Grad BC Max", ["epoch", "grad_bc_max"]))
            choose_plot.choose().plot()

            self.plot_convergence_intervals(loss_array=grad_bc_max_array, task=task, plot_title="Grad BC Max",
                                            epoch=epoch,
                                            value_name="grad_bc_max")
            self.save_to_data(data=save_data,
                              title="grad_bc_max",
                              x=numpy.linspace(1, epoch, epoch),
                              y=grad_bc_max_array)

        if grad_data_max_array is not None and len(grad_data_max_array) > 0:
            grad_data_max_array /= equations_amount
            space = Space([numpy.linspace(1, epoch, epoch)])
            choose_plot = ChoosePlot(space, grad_data_max_array,
                                     self.__get_plot_path(task.get_task_name(), "Grad_Data_Max"),
                                     PlotData("Grad Data Max", ["epoch", "grad_data_max"]))
            choose_plot.choose().plot()

            self.plot_convergence_intervals(loss_array=grad_data_max_array, task=task, plot_title="Grad Data Max",
                                            epoch=epoch,
                                            value_name="grad_data_max")
            self.save_to_data(data=save_data,
                              title="grad_data_max",
                              x=numpy.linspace(1, epoch, epoch),
                              y=grad_data_max_array)

        if grad_pde_mean_bc_array is not None and len(grad_pde_mean_bc_array) > 0:
            grad_pde_mean_bc_array /= equations_amount
            space = Space([numpy.linspace(1, epoch, epoch)])
            choose_plot = ChoosePlot(space, grad_pde_mean_bc_array,
                                     self.__get_plot_path(task.get_task_name(), "Grad_PDE_Mean_BC"),
                                     PlotData("Grad PDE Mean (BC)", ["epoch", "grad_pde_mean_bc"]))
            choose_plot.choose().plot()

            self.plot_convergence_intervals(loss_array=grad_pde_mean_bc_array, task=task,
                                            plot_title="Grad PDE Mean (BC)",
                                            epoch=epoch,
                                            value_name="grad_pde_mean_bc")
            self.save_to_data(data=save_data,
                              title="grad_pde_mean_bc",
                              x=numpy.linspace(1, epoch, epoch),
                              y=grad_pde_mean_bc_array)
        if grad_pde_mean_data_array is not None and len(grad_pde_mean_data_array) > 0:
            grad_pde_mean_data_array /= equations_amount
            space = Space([numpy.linspace(1, epoch, epoch)])
            choose_plot = ChoosePlot(space, grad_pde_mean_data_array,
                                     self.__get_plot_path(task.get_task_name(), "Grad_PDE_Mean_Data"),
                                     PlotData("Grad PDE Mean (Data)", ["epoch", "grad_pde_mean_data"]))
            choose_plot.choose().plot()

            self.plot_convergence_intervals(loss_array=grad_pde_mean_data_array, task=task,
                                            plot_title="Grad PDE Mean (Data)",
                                            epoch=epoch,
                                            value_name="grad_pde_mean_data")
            self.save_to_data(data=save_data,
                              title="grad_pde_mean_data",
                              x=numpy.linspace(1, epoch, epoch),
                              y=grad_pde_mean_data_array)

        if grad_data_mean_array is not None and len(grad_data_mean_array) > 0:
            grad_data_mean_array /= equations_amount
            space = Space([numpy.linspace(1, epoch, epoch)])
            choose_plot = ChoosePlot(space, grad_data_mean_array,
                                     self.__get_plot_path(task.get_task_name(), "Grad_Data_Mean"),
                                     PlotData("Grad Data Mean", ["epoch", "grad_data_mean"]))
            choose_plot.choose().plot()

            self.plot_convergence_intervals(loss_array=grad_data_mean_array, task=task, plot_title="Grad Data Mean",
                                            epoch=epoch,
                                            value_name="grad_data_mean")
            self.save_to_data(data=save_data,
                              title="grad_data_mean",
                              x=numpy.linspace(1, epoch, epoch),
                              y=grad_data_mean_array)

        if grad_bc_mean_array is not None and len(grad_bc_mean_array) > 0:
            grad_bc_mean_array /= equations_amount
            space = Space([numpy.linspace(1, epoch, epoch)])
            choose_plot = ChoosePlot(space, grad_bc_mean_array,
                                     self.__get_plot_path(task.get_task_name(), "Grad_BC_Mean"),
                                     PlotData("Grad BC Mean", ["epoch", "grad_bc_mean"]))
            choose_plot.choose().plot()

            self.plot_convergence_intervals(loss_array=grad_bc_mean_array, task=task, plot_title="Grad BC Mean",
                                            epoch=epoch,
                                            value_name="grad_bc_mean")
            self.save_to_data(data=save_data,
                              title="grad_bc_mean",
                              x=numpy.linspace(1, epoch, epoch),
                              y=grad_bc_mean_array)

        if grad_ratio_mean_bc_array is not None and len(grad_ratio_mean_bc_array) > 0:
            grad_ratio_mean_bc_array /= equations_amount
            space = Space([numpy.linspace(1, epoch, epoch)])
            choose_plot = ChoosePlot(space, grad_ratio_mean_bc_array,
                                     self.__get_plot_path(task.get_task_name(), "Grad_Ratio_Mean_BC"),
                                     PlotData("Grad Ratio Mean (PDE vs BC)", ["epoch", "grad_ratio_mean_bc"]))
            choose_plot.choose().plot()

            self.plot_convergence_intervals(loss_array=grad_ratio_mean_bc_array, task=task,
                                            plot_title="Grad Ratio Mean (PDE vs BC)",
                                            epoch=epoch,
                                            value_name="grad_ratio_mean_bc")
            self.save_to_data(data=save_data,
                              title="grad_ratio_mean_bc",
                              x=numpy.linspace(1, epoch, epoch),
                              y=grad_ratio_mean_bc_array)

        if grad_ratio_max_bc_array is not None and len(grad_ratio_max_bc_array) > 0:
            grad_ratio_max_bc_array /= equations_amount
            space = Space([numpy.linspace(1, epoch, epoch)])
            choose_plot = ChoosePlot(space, grad_ratio_max_bc_array,
                                     self.__get_plot_path(task.get_task_name(), "Grad_Ratio_Max_BC"),
                                     PlotData("Grad Ratio Max (PDE vs BC)", ["epoch", "grad_ratio_max_bc"]))
            choose_plot.choose().plot()

            self.plot_convergence_intervals(loss_array=grad_ratio_max_bc_array, task=task,
                                            plot_title="Grad Ratio Max (PDE vs BC)",
                                            epoch=epoch,
                                            value_name="grad_ratio_max_bc")
            self.save_to_data(data=save_data,
                              title="grad_ratio_max_bc",
                              x=numpy.linspace(1, epoch, epoch),
                              y=grad_ratio_max_bc_array)

        if grad_ratio_max_to_mean_bc_array is not None and len(grad_ratio_max_to_mean_bc_array) > 0:
            grad_ratio_max_to_mean_bc_array /= equations_amount
            space = Space([numpy.linspace(1, epoch, epoch)])
            choose_plot = ChoosePlot(space, grad_ratio_max_to_mean_bc_array,
                                     self.__get_plot_path(task.get_task_name(), "Grad_Ratio_Max_To_Mean_BC"),
                                     PlotData("Grad Ratio Max to Mean (PDE vs BC)",
                                              ["epoch", "grad_ratio_max_to_mean_bc"]))
            choose_plot.choose().plot()

            self.plot_convergence_intervals(loss_array=grad_ratio_max_to_mean_bc_array, task=task,
                                            plot_title="Grad Ratio Max to Mean (PDE vs BC)",
                                            epoch=epoch,
                                            value_name="grad_ratio_max_to_mean_bc")
            self.save_to_data(data=save_data,
                              title="grad_ratio_max_to_mean_bc",
                              x=numpy.linspace(1, epoch, epoch),
                              y=grad_ratio_max_to_mean_bc_array)

        if grad_ratio_mean_data_array is not None and len(grad_ratio_mean_data_array) > 0:
            grad_ratio_mean_data_array /= equations_amount
            space = Space([numpy.linspace(1, epoch, epoch)])
            choose_plot = ChoosePlot(space, grad_ratio_mean_data_array,
                                     self.__get_plot_path(task.get_task_name(), "Grad_Ratio_Mean_Data"),
                                     PlotData("Grad Ratio Mean (PDE vs Data)", ["epoch", "grad_ratio_mean_data"]))
            choose_plot.choose().plot()

            self.plot_convergence_intervals(loss_array=grad_ratio_mean_data_array, task=task,
                                            plot_title="Grad Ratio Mean (PDE vs Data)",
                                            epoch=epoch,
                                            value_name="grad_ratio_mean_data")
            self.save_to_data(data=save_data,
                              title="grad_ratio_mean_data",
                              x=numpy.linspace(1, epoch, epoch),
                              y=grad_ratio_mean_data_array)

        if grad_ratio_max_data_array is not None and len(grad_ratio_max_data_array) > 0:
            grad_ratio_max_data_array /= equations_amount
            space = Space([numpy.linspace(1, epoch, epoch)])
            choose_plot = ChoosePlot(space, grad_ratio_max_data_array,
                                     self.__get_plot_path(task.get_task_name(), "Grad_Ratio_Max_Data"),
                                     PlotData("Grad Ratio Max (PDE vs Data)", ["epoch", "grad_ratio_max_data"]))
            choose_plot.choose().plot()

            self.plot_convergence_intervals(loss_array=grad_ratio_max_data_array, task=task,
                                            plot_title="Grad Ratio Max (PDE vs Data)",
                                            epoch=epoch,
                                            value_name="grad_ratio_max_data")
            self.save_to_data(data=save_data,
                              title="grad_ratio_max_data",
                              x=numpy.linspace(1, epoch, epoch),
                              y=grad_ratio_max_data_array)

        if grad_ratio_max_to_mean_data_array is not None and len(grad_ratio_max_to_mean_data_array) > 0:
            grad_ratio_max_to_mean_data_array /= equations_amount
            space = Space([numpy.linspace(1, epoch, epoch)])
            choose_plot = ChoosePlot(space, grad_ratio_max_to_mean_data_array,
                                     self.__get_plot_path(task.get_task_name(), "Grad_Ratio_Max_To_Mean_Data"),
                                     PlotData("Grad Ratio Max to Mean (PDE vs Data)",
                                              ["epoch", "grad_ratio_max_to_mean_data"]))
            choose_plot.choose().plot()

            self.plot_convergence_intervals(loss_array=grad_ratio_max_to_mean_data_array, task=task,
                                            plot_title="Grad Ratio Max to Mean (PDE vs Data)",
                                            epoch=epoch,
                                            value_name="grad_ratio_max_to_mean_data")
            self.save_to_data(data=save_data,
                              title="grad_ratio_max_to_mean_data",
                              x=numpy.linspace(1, epoch, epoch),
                              y=grad_ratio_max_to_mean_data_array)

        train_var_data = self.__handle_variables_plot(variables_array=variables_array,
                                                      task=task,
                                                      equations_amount=equations_amount,
                                                      epoch=epoch,
                                                      save_data=save_data,
                                                      plot_title="Trainable variable",
                                                      exact_var=equations[0].
                                                      get_solution_function().get_exact_trainable_variables_array())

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

        train_var_data['last_mean_square_error'] = mean_square_error[len(mean_square_error) - 1]
        if loss_array is not None and len(loss_array) > 0:
            train_var_data['last_loss'] = loss_array[len(loss_array) - 1]

        if network_stiffness_array is not None and len(network_stiffness_array) > 0:
            train_var_data['last_network_stiffness'] = network_stiffness_array[len(network_stiffness_array) - 1]

        if loss_pde_array is not None and len(loss_pde_array) > 0:
            train_var_data['last_loss_pde'] = loss_pde_array[len(loss_pde_array) - 1]

        if loss_conditions_array is not None and len(loss_conditions_array) > 0:
            train_var_data['last_loss_conditions'] = loss_conditions_array[len(loss_conditions_array) - 1]

        if loss_conditions_data_array is not None and len(loss_conditions_data_array) > 0:
            train_var_data['last_loss_conditions_data'] = loss_conditions_data_array[
                len(loss_conditions_data_array) - 1]

        if grad_pde_max_bc_array is not None and len(grad_pde_max_bc_array) > 0:
            train_var_data['last_grad_pde_max_bc'] = grad_pde_max_bc_array[len(grad_pde_max_bc_array) - 1]
        if grad_pde_max_data_array is not None and len(grad_pde_max_data_array) > 0:
            train_var_data['last_grad_pde_max_data'] = grad_pde_max_data_array[len(grad_pde_max_data_array) - 1]

        if grad_bc_max_array is not None and len(grad_bc_max_array) > 0:
            train_var_data['last_grad_bc_max'] = grad_bc_max_array[len(grad_bc_max_array) - 1]

        if grad_data_max_array is not None and len(grad_data_max_array) > 0:
            train_var_data['last_grad_data_max'] = grad_data_max_array[len(grad_data_max_array) - 1]

        if grad_pde_mean_bc_array is not None and len(grad_pde_mean_bc_array) > 0:
            train_var_data['last_grad_pde_mean_bc'] = grad_pde_mean_bc_array[len(grad_pde_mean_bc_array) - 1]
        if grad_pde_mean_data_array is not None and len(grad_pde_mean_data_array) > 0:
            train_var_data['last_grad_pde_mean_data'] = grad_pde_mean_data_array[len(grad_pde_mean_data_array) - 1]

        if grad_data_mean_array is not None and len(grad_data_mean_array) > 0:
            train_var_data['last_grad_data_mean'] = grad_data_mean_array[len(grad_data_mean_array) - 1]

        if grad_bc_mean_array is not None and len(grad_bc_mean_array) > 0:
            train_var_data['last_grad_bc_mean'] = grad_bc_mean_array[len(grad_bc_mean_array) - 1]

        if grad_ratio_mean_bc_array is not None and len(grad_ratio_mean_bc_array) > 0:
            train_var_data['last_grad_ratio_mean_bc'] = grad_ratio_mean_bc_array[len(grad_ratio_mean_bc_array) - 1]

        if grad_ratio_max_bc_array is not None and len(grad_ratio_max_bc_array) > 0:
            train_var_data['last_grad_ratio_max_bc'] = grad_ratio_max_bc_array[len(grad_ratio_max_bc_array) - 1]

        if grad_ratio_max_to_mean_bc_array is not None and len(grad_ratio_max_to_mean_bc_array) > 0:
            train_var_data['last_grad_ratio_max_to_mean_bc'] = grad_ratio_max_to_mean_bc_array[
                len(grad_ratio_max_to_mean_bc_array) - 1]

        if grad_ratio_mean_data_array is not None and len(grad_ratio_mean_data_array) > 0:
            train_var_data['last_grad_ratio_mean_data'] = grad_ratio_mean_data_array[
                len(grad_ratio_mean_data_array) - 1]

        if grad_ratio_max_data_array is not None and len(grad_ratio_max_data_array) > 0:
            train_var_data['last_grad_ratio_max_data'] = grad_ratio_max_data_array[
                len(grad_ratio_max_data_array) - 1]

        if grad_ratio_max_to_mean_data_array is not None and len(grad_ratio_max_to_mean_data_array) > 0:
            train_var_data['last_grad_ratio_max_to_mean_data'] = grad_ratio_max_to_mean_data_array[
                len(grad_ratio_max_to_mean_data_array) - 1]
        converted_data = {}

        exact_solution = equations[0].get_exact_solution()
        max_percent_error = None
        if exact_solution is not None:
            exact_y = exact_solution.calculate_as_numpy(test_space)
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
                abs_error += abs_error_function.calculate(test_space)

                percent_error_function = PercentError(ai_solution, exact_solution)
                percent_error_1 = percent_error_function.calculate(test_space)
                if percent_error_1 is None:
                    percent_error = None
                else:
                    percent_error += percent_error_1
                max_error += self.__get_max_error(abs_error_function.calculate(test_space))
                avg_error += self.__get_avg_error(abs_error_function.calculate(test_space))
                min_error += self.__get_min_error(abs_error_function.calculate(test_space))

            max_error /= equations_amount
            avg_error /= equations_amount
            min_error /= equations_amount
            abs_error /= equations_amount

            train_var_data['last_max_abs_error'] = tensorflow.reduce_max(abs_error)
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
                    ev = []
                    for v in variable:
                        ev.append(tensorflow.abs(v - e_var))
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

        while threshold > loss_array[-1]:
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
