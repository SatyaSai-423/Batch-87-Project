"""Application entry point for BudgetAwareAutoML."""

from automl.data_loader import DataLoader
from automl.trainer import AutoMLTrainer


if __name__ == "__main__":
    loader = DataLoader("datasets/adult_income.csv")
    df = loader.load_data()

    trainer = AutoMLTrainer(
        df,
        target_column="target",
        dataset_name="adult_income",
        time_budget=60,
        algorithm_mode="proposed",
    )
    result = trainer.run()

    print(result)
