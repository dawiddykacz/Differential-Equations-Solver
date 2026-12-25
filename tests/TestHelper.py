from repositories import TaskRepository
from repositories.TaskRepository import TasksRepository
from solvers.models.ModelConfiguration import ModelWithOptimizationConfiguration, ModelConfiguration, WangParams
from tasks.ai.article.examples.ArticleExamplesImport import *
from tasks.ai.secondDegree.SecondDegreeImport import *


def add_all_first_degree(task_repository: TaskRepository):
    task_repository.add_task(FirstProblemSimpleTask())
    task_repository.add_task(FirstProblemLossTask())
    task_repository.add_task(FirstProblemLossWithWeightTask())

    task_repository.add_task(FifthProblemSimpleTask())
    task_repository.add_task(FifthProblemLossTask())
    task_repository.add_task(FifthProblemLossWithWeightTask())


def add_all_second_degree(task_repository: TaskRepository):
    task_repository.add_task(ExampleFirst2ProblemLossTask())
    task_repository.add_task(ExampleFirst2ProblemLossWithWeightTask())
    task_repository.add_task(ExampleFirst2ProblemLossTaskWithTrainableVariable(with_noise=True))
    task_repository.add_task(ExampleFirst2ProblemLossWithWeightTaskWithTrainableVariable(with_noise=True))
    task_repository.add_task(ExampleThird2ProblemLossTask())
    task_repository.add_task(ExampleThird2ProblemLossWithWeightTask())
    task_repository.add_task(ExampleSimpleThird2ProblemLossTask())
    task_repository.add_task(ExampleThird2ProblemLossTaskWithTrainableVariable(with_noise=True))
    task_repository.add_task(ExampleThird2ProblemLossWithWeightTaskWithTrainableVariable(with_noise=True))
    task_repository.add_task(ExampleSimpleThird2ProblemLossTaskWithTrainableVariable(with_noise=True))
    task_repository.add_task(ExampleSimpleThird2ProblemLossWithWeightTaskWithTrainableVariable(with_noise=True))


def configure_solver(model_with_optimization: bool, wang_configuration: bool, optimize_condition_weight: bool):
    model_with_optimization_configuration = ModelWithOptimizationConfiguration(epochs=50, number_of_trials=2) \
        if model_with_optimization else None
    model_configuration = ModelConfiguration()
    wang_params = WangParams(hidden_dim=10, activation_function='sigmoid') if wang_configuration else None
    model_configuration.configure(model_with_optimization=model_with_optimization_configuration,
                                  wang_configuration=wang_params, optimize_condition_weight=optimize_condition_weight)


def get_tests_repository_with_all_equations():
    task_repository = TasksRepository()

    add_all_first_degree(task_repository)
    add_all_second_degree(task_repository)

    return task_repository
