"""MySQL-backed experiment history route."""

from fastapi import APIRouter, HTTPException

from automl.database import (
	DatabaseConfigurationError,
	DatabasePersistenceError,
	list_experiments,
)


router = APIRouter()


@router.get("/history")
def get_history() -> list[dict[str, object]]:
	"""Return experiment records from the application database."""
	try:
		records = list_experiments()
		for record in records:
			record.update(
				{
					"run_id": record["experiment_id"],
					"requested_task_type": None,
					"resolved_task_type": record["task_type"],
					"dataset_hash": None,
					"validation_score": None,
					"test_score": record["score"],
					"metric_name": record["metric_used"],
					"energy_wh": None,
					"energy_unit": "Wh",
					"energy_status": "unavailable",
					"energy_source": "none",
					"carbon_gco2e": None,
					"carbon_unit": "gCO2e",
					"carbon_status": "unavailable",
					"carbon_intensity_value": None,
					"carbon_intensity_unit": None,
					"carbon_intensity_source": None,
					"carbon_calculation_method": None,
					"carbon_underlying_energy_status": "unavailable",
					"carbon_underlying_energy_source": "none",
					"carbon_unavailable_reason": (
						"Energy and carbon provenance were not stored in history."
					),
				}
			)
		return records
	except (DatabaseConfigurationError, DatabasePersistenceError) as error:
		raise HTTPException(status_code=503, detail=str(error)) from error
