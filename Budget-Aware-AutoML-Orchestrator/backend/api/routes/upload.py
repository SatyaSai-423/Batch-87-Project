"""Dataset upload and preprocessing routes."""

from pathlib import Path

import pandas as pd
from fastapi import APIRouter, File, HTTPException, UploadFile
from pydantic import BaseModel

from automl.data_loader import DataLoader
from automl.preprocessor import PREPROCESSING_FIT_SCOPE
from automl.task_type import TaskType, resolve_task_type


router = APIRouter()
UPLOADS_DIRECTORY = Path(__file__).resolve().parents[2] / "datasets" / "uploads"


def _column_task_types(data: pd.DataFrame) -> dict[str, str | None]:
	"""Classify each column with the same target logic used for training."""
	task_types: dict[str, str | None] = {}
	for column in data.columns:
		try:
			task_types[column] = resolve_task_type(data[column])
		except (TypeError, ValueError):
			task_types[column] = None
	return task_types


class PreprocessRequest(BaseModel):
	"""Request body for preprocessing an uploaded dataset."""

	filename: str
	target_column: str
	task_type: TaskType = "auto"


def _uploaded_file_path(filename: str) -> Path:
	"""Resolve a filename inside the upload directory without path traversal."""
	safe_name = Path(filename).name
	if not safe_name or safe_name != filename:
		raise HTTPException(status_code=400, detail="Invalid filename")
	return UPLOADS_DIRECTORY / safe_name


@router.post("/upload")
async def upload_dataset(file: UploadFile = File(...)) -> dict[str, object]:
	"""Save and inspect an uploaded CSV dataset."""
	if not file.filename or Path(file.filename).suffix.lower() != ".csv":
		raise HTTPException(status_code=400, detail="Only .csv files are supported")

	path = _uploaded_file_path(file.filename)
	UPLOADS_DIRECTORY.mkdir(parents=True, exist_ok=True)
	path.write_bytes(await file.read())

	try:
		data = DataLoader(path).load_data()
	except FileNotFoundError as error:
		raise HTTPException(status_code=404, detail=str(error)) from error
	except ValueError as error:
		path.unlink(missing_ok=True)
		raise HTTPException(status_code=400, detail=str(error)) from error
	except pd.errors.ParserError as error:
		path.unlink(missing_ok=True)
		raise HTTPException(status_code=400, detail="Invalid CSV dataset") from error

	preview = data.head(5).where(data.head(5).notna(), None).to_dict(orient="records")
	return {
		"filename": path.name,
		"rows": len(data),
		"columns": data.columns.tolist(),
		"preview": preview,
		"task_types": _column_task_types(data),
	}


@router.post("/preprocess")
async def preprocess_dataset(request: PreprocessRequest) -> dict[str, object]:
	"""Validate and stage raw data for train-split-first preprocessing."""
	path = _uploaded_file_path(request.filename)
	if not path.exists():
		raise HTTPException(status_code=404, detail="Uploaded dataset not found")
	if path.suffix.lower() != ".csv":
		raise HTTPException(status_code=400, detail="Only .csv files are supported")

	try:
		data = DataLoader(path).load_data()
		if request.target_column not in data.columns:
			raise ValueError(f"Target column not found: {request.target_column}")
		resolved_task_type = resolve_task_type(
			data[request.target_column],
			request.task_type,
		)
		processed_path = UPLOADS_DIRECTORY / f"processed_{request.filename}"
		processed_path.write_bytes(path.read_bytes())
		features = data.drop(columns=[request.target_column])
		numeric_columns = features.select_dtypes(include="number").columns.tolist()
		categorical_columns = features.select_dtypes(exclude="number").columns.tolist()
		metadata = {
			"original_rows": len(data),
			"final_rows": len(data),
			"removed_duplicates": 0,
			"removed_constant_columns": [],
			"numeric_columns": numeric_columns,
			"categorical_columns": categorical_columns,
			"encoded_columns": [],
			"feature_count": len(features.columns),
			"preprocessing_fit_scope": PREPROCESSING_FIT_SCOPE,
		}
	except FileNotFoundError as error:
		raise HTTPException(status_code=404, detail=str(error)) from error
	except (TypeError, ValueError) as error:
		raise HTTPException(status_code=400, detail=str(error)) from error
	except Exception as error:
		raise HTTPException(status_code=500, detail=f"Preprocessing failed: {error}") from error

	return {
		"processed_file": processed_path.name,
		"task_type": resolved_task_type,
		"requested_task_type": request.task_type,
		"resolved_task_type": resolved_task_type,
		**metadata,
	}