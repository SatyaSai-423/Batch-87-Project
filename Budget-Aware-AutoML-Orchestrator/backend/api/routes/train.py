"""Training route for uploaded raw datasets staged by the preprocessing endpoint."""

from pathlib import Path
import time

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from automl.data_loader import DataLoader
from automl.database import (
	DatabaseConfigurationError,
	DatabasePersistenceError,
	initialize_database,
)
from automl.result_contract import build_comparison_payload, json_safe_value
from automl.task_type import TaskType
from automl.trainer import AutoMLTrainer, BudgetLimitedTrainingError


router = APIRouter()
UPLOADS_DIRECTORY = Path(__file__).resolve().parents[2] / "datasets" / "uploads"


class TrainRequest(BaseModel):
	"""Request body for an AutoML training run."""

	filename: str
	target_column: str
	time_budget: int = 30
	task_type: TaskType = "auto"


def _uploaded_file_path(filename: str) -> Path:
	"""Resolve a filename inside the upload directory without path traversal."""
	safe_name = Path(filename).name
	if not safe_name or safe_name != filename:
		raise HTTPException(status_code=400, detail="Invalid filename")
	if Path(safe_name).suffix.lower() != ".csv":
		raise HTTPException(status_code=400, detail="Only .csv files are supported")
	return UPLOADS_DIRECTORY / safe_name


@router.post("/train")
def train_dataset(request: TrainRequest) -> dict[str, object]:
	"""Load an uploaded dataset and run the existing AutoML trainer."""
	request_started_at = time.monotonic()
	path = _uploaded_file_path(request.filename)
	if not path.exists() or not path.is_file():
		raise HTTPException(status_code=404, detail="Uploaded dataset not found")

	try:
		initialize_database()
		data = DataLoader(path).load_data()
		result = AutoMLTrainer(
			data,
			target_column=request.target_column,
			dataset_name=path.stem,
			dataset_source=str(path),
			time_budget=request.time_budget,
			task_type=request.task_type,
			deadline=request_started_at + request.time_budget,
			operation_started_at=request_started_at,
			algorithm_mode="proposed",
		).run()
	except FileNotFoundError as error:
		raise HTTPException(status_code=404, detail=str(error)) from error
	except ValueError as error:
		raise HTTPException(status_code=400, detail=str(error)) from error
	except (DatabaseConfigurationError, DatabasePersistenceError) as error:
		raise HTTPException(status_code=503, detail=str(error)) from error
	except BudgetLimitedTrainingError as error:
		raise HTTPException(
			status_code=409,
			detail=str(error),
			headers={"X-Training-Outcome": "budget_limited"},
		) from error
	except Exception as error:
		raise HTTPException(status_code=500, detail=f"Training failed: {error}") from error

	response = json_safe_value(dict(result))
	if "training_compute_time" in response:
		response["training_time"] = response["training_compute_time"]
	response["comparison"] = build_comparison_payload(response)
	api_elapsed_time = time.monotonic() - request_started_at
	response["api_elapsed_time"] = api_elapsed_time
	if "time_budget" in response:
		budget_exceeded = api_elapsed_time > response["time_budget"]
		response.update(
			{
				"total_elapsed_time": api_elapsed_time,
				"end_to_end_elapsed_time": api_elapsed_time,
				"budget_status": (
					"fit_completed_after_deadline"
					if budget_exceeded
					else "within_budget"
				),
				"budget_exceeded": budget_exceeded,
				"budget_exceeded_reason": (
					"The complete /train request completed after the global deadline."
					if budget_exceeded
					else None
				),
			}
		)
		response["comparison"] = build_comparison_payload(response)
	return response
