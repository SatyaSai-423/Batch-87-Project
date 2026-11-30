"""Budget-aware Optuna optimization with a stable import facade."""

import time

import optuna

from automl.metrics import calculate_metric

from .config import OptunaConfig
from .core import _DeadlineReachedBeforeFit, _fit_candidate, tune_selected_model
from .fidelity import (
	FIDELITY_LEVELS,
	FIDELITY_PROMOTION_RULE,
	FIDELITY_STRATEGY,
	MINIMUM_STAGE_START_SECONDS,
	OPTUNA_STAGE_MEASUREMENT_BOUNDARY,
	PROMOTION_MIN_HISTORY,
	PROMOTION_POLICY,
	PROMOTION_TOLERANCE,
	TRAINING_RESOURCE_PARAMETERS,
	candidate_energy_comparison_issue,
	candidate_energy_records_comparable,
	_parameters_at_fidelity,
	_summarize_multifidelity_trials,
	_trial_history,
	_used_training_resource,
	should_promote,
)
from .model_families import (
	CLASSIFICATION_ONLY_FAMILIES,
	FLAML_ESTIMATOR_FAMILIES,
	_LabelEncodedClassifier,
	_create_estimator,
	model_family,
	normalize_flaml_parameters,
)
from .pareto import (
	ParetoAnalysisResult,
	ParetoCandidate,
	ParetoProvenanceGroup,
	ExcludedParetoCandidate,
	SELECTION_QUALITY_TOLERANCE,
	analyze_pareto_candidates,
	select_pareto_candidate,
	ParetoSelectionError,
)
from .pareto_reporting import (
	best_quality_by_stratum,
	compare_pareto_analyses,
	energy_at_quality_target,
	frontier_size_by_stratum,
	lowest_energy_by_stratum,
	quality_at_energy_budget,
	summarize_pareto_analysis,
)
from .refit import _empty_result, fit_final_model
from .search_spaces import _suggest_parameters

__all__ = [
	"OptunaConfig",
	"tune_selected_model",
	"fit_final_model",
	"model_family",
	"normalize_flaml_parameters",
	"FLAML_ESTIMATOR_FAMILIES",
	"CLASSIFICATION_ONLY_FAMILIES",
	"FIDELITY_LEVELS",
	"FIDELITY_STRATEGY",
	"FIDELITY_PROMOTION_RULE",
	"PROMOTION_POLICY",
	"PROMOTION_TOLERANCE",
	"PROMOTION_MIN_HISTORY",
	"TRAINING_RESOURCE_PARAMETERS",
	"MINIMUM_STAGE_START_SECONDS",
	"OPTUNA_STAGE_MEASUREMENT_BOUNDARY",
	"candidate_energy_comparison_issue",
	"candidate_energy_records_comparable",
	"analyze_pareto_candidates",
	"select_pareto_candidate",
	"SELECTION_QUALITY_TOLERANCE",
	"ParetoSelectionError",
	"ParetoAnalysisResult",
	"ParetoCandidate",
	"ParetoProvenanceGroup",
	"ExcludedParetoCandidate",
	"summarize_pareto_analysis",
	"quality_at_energy_budget",
	"energy_at_quality_target",
	"frontier_size_by_stratum",
	"best_quality_by_stratum",
	"lowest_energy_by_stratum",
	"compare_pareto_analyses",
	"should_promote",
]
