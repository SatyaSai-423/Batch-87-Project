# Budget-Aware AutoML Orchestrator

## Project Introduction

Automated machine-learning searches can improve predictive performance, but
they also consume computational time and energy. Our project, Budget-Aware AutoML Orchestrator, is designed to automate machine learning model selection and hyperparameter optimization under a defined computational budget. It integrates FLAML, Optuna, multi-fidelity evaluation, Pareto-based model selection, and energy and carbon estimation to identify models that balance predictive performance with computational resource efficiency.

## Project Objectives

- Automate machine learning model selection and hyperparameter optimization under a user-defined computational time budget.
- Support both classification and regression tasks on tabular datasets.
- Integrate FLAML and Optuna with multi-fidelity evaluation to improve the efficiency of model search.
- Balance predictive performance with computational resource usage through Pareto-based model selection.
- Evaluate selected models using validation and held-out test data, while tracking training time, energy consumption and estimated carbon emissions.
- Maintain experiment results and tracking information for review and reproducibility.

## Key Features

- Upload CSV datasets, select a target column and preprocess input features.
- Configure and run automated machine learning experiments within a specified time budget.
- Use FLAML for estimator selection and Optuna for hyperparameter optimization.
- Apply multi-fidelity evaluation to assess and promote promising candidates at different resource levels.
- Use Pareto-based model selection to balance validation quality and candidate-stage carbon estimates when valid emissions factors and comparable measurements are available.
- Refit the selected model and evaluate its predictive performance on held-out test data.
- Monitor training time, energy consumption and estimated carbon emissions.
- Review experiment results, execution history, resource measurements and study reports.
