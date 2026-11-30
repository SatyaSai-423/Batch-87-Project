import {
  Box,
  Grid,
  Paper,
  Typography,
} from '@mui/material';
import {
  firstAvailableValue,
  formatDisplayValue,
  formatProvenanceValue,
  formatQuantity,
  formatSeconds,
} from '../utils/resultsDisplay';

function BudgetResourcesCard({ results }) {
  const comparison = results.comparison ?? {};
  const summary = comparison.summary ?? {};
  const resources = comparison.resources ?? {};
  const telemetry = results.resource_telemetry ?? {};
  const accounting = comparison.carbon_accounting ?? {};
  const runCarbon = accounting.run_level ?? results.carbon?.run_level ?? {};
  const selectedCarbon = accounting.selected_candidate
    ?? results.pareto_selected_carbon
    ?? {};
  const finalRefitCarbon = accounting.final_refit ?? {};
  const finalRefitEnergy = results.final_refit_energy ?? {};
  const requestedBudget = firstAvailableValue(
    summary.budget_requested,
    results.time_budget,
    results.total_budget,
  );
  const usedBudget = firstAvailableValue(
    summary.budget_used,
    results.training_compute_time,
    results.training_time,
  );
  const budgetValues = [
    { label: 'Requested budget', value: formatSeconds(requestedBudget) },
    { label: 'Used budget', value: formatSeconds(usedBudget) },
    { label: 'Remaining budget', value: formatSeconds(summary.budget_remaining) },
    { label: 'Budget status', value: formatDisplayValue(firstAvailableValue(summary.budget_status, results.budget_status)) },
    {
      label: 'Budget exceeded',
      value: formatDisplayValue(firstAvailableValue(summary.budget_exceeded, results.budget_exceeded)),
    },
  ];

  const runEnergy = {
    value: firstAvailableValue(resources.energy_wh, telemetry.energy_wh),
    unit: firstAvailableValue(resources.energy_unit, telemetry.energy_unit, 'Wh'),
    status: firstAvailableValue(resources.energy_status, telemetry.energy_status),
    source: firstAvailableValue(resources.energy_source, telemetry.energy_source),
    scope: firstAvailableValue(resources.energy_scope, telemetry.energy_scope),
    method: firstAvailableValue(resources.energy_method, telemetry.energy_method),
    measurementType: firstAvailableValue(resources.energy_measurement_type, telemetry.energy_measurement_type),
  };
  const selectedEnergy = {
    value: results.pareto_selected_energy_wh,
    unit: 'Wh',
    status: results.pareto_selected_energy_status,
    source: results.pareto_selected_energy_source,
    scope: results.pareto_selected_energy_scope,
    method: results.pareto_selected_energy_method,
    measurementType: results.pareto_selected_energy_measurement_type,
  };
  const finalRefitEnergyDetails = {
    value: firstAvailableValue(finalRefitCarbon.energy_wh, finalRefitEnergy.energy_wh),
    status: firstAvailableValue(finalRefitCarbon.energy_status, finalRefitEnergy.energy_status),
    source: firstAvailableValue(finalRefitCarbon.energy_source, finalRefitEnergy.energy_source),
    scope: firstAvailableValue(finalRefitCarbon.energy_scope, finalRefitEnergy.energy_scope),
    method: firstAvailableValue(finalRefitEnergy.energy_method),
  };
  const runCarbonValue = firstAvailableValue(resources.carbon_gco2e, runCarbon.carbon_gco2e);
  const runCarbonUnit = firstAvailableValue(resources.carbon_unit, runCarbon.carbon_unit);
  const runCarbonStatus = firstAvailableValue(resources.carbon_status, runCarbon.carbon_status);
  const configuredIntensityValue = firstAvailableValue(
    resources.carbon_intensity_value,
    runCarbon.carbon_intensity_value,
  );
  const convertedIntensityValue = firstAvailableValue(
    resources.carbon_intensity_gco2e_per_kwh,
    runCarbon.carbon_intensity_gco2e_per_kwh,
  );
  const intensityValue = firstAvailableValue(configuredIntensityValue, convertedIntensityValue);
  const intensityUnit = firstAvailableValue(
    resources.carbon_intensity_unit,
    runCarbon.carbon_intensity_unit,
    configuredIntensityValue === undefined && convertedIntensityValue !== undefined
      ? 'gCO2e/kWh'
      : undefined,
  );
  const selectedCarbonValue = firstAvailableValue(
    selectedCarbon.carbon_gco2e,
    summary.selected_candidate_carbon_gco2e,
    results.pareto_selected_carbon_gco2e,
  );
  const selectedCarbonUnit = firstAvailableValue(
    selectedCarbon.carbon_unit,
    results.pareto_selected_carbon_unit,
  );

  const resourceCards = [
    {
      title: 'Run Energy',
      value: formatQuantity(runEnergy.value, runEnergy.unit),
      details: [
        ['Status', formatDisplayValue(runEnergy.status)],
        ['Source', formatProvenanceValue(runEnergy.source)],
      ],
      accent: '#1769AA',
    },
    {
      title: 'Run Carbon',
      value: formatQuantity(runCarbonValue, runCarbonUnit),
      details: [
        ['Status', formatDisplayValue(runCarbonStatus)],
        ['Carbon intensity', formatQuantity(intensityValue, intensityUnit)],
      ],
      accent: '#102A43',
    },
    {
      title: 'Selected Candidate Energy',
      value: formatQuantity(selectedEnergy.value, selectedEnergy.unit),
      details: [
        ['Status', formatDisplayValue(selectedEnergy.status)],
        ['Source', formatProvenanceValue(selectedEnergy.source)],
      ],
      accent: '#1769AA',
    },
    {
      title: 'Selected Candidate Carbon',
      value: formatQuantity(selectedCarbonValue, selectedCarbonUnit),
      details: [
        ['Status', formatDisplayValue(firstAvailableValue(selectedCarbon.carbon_status, results.pareto_selected_carbon_status))],
        ['Scope', formatProvenanceValue(firstAvailableValue(results.pareto_selected_carbon_scope, selectedCarbon.carbon_scope))],
      ],
      accent: '#102A43',
    },
    {
      title: 'Final Refit Energy',
      value: formatQuantity(finalRefitEnergyDetails.value, 'Wh'),
      details: [
        ['Status', formatDisplayValue(finalRefitEnergyDetails.status)],
        ['Scope', formatProvenanceValue(finalRefitEnergyDetails.scope)],
      ],
      accent: '#1769AA',
    },
  ];

  return (
    <Box sx={{ mt: { xs: 3, md: 4 } }}>
      <Typography variant="h5" sx={{ fontFamily: 'Inter', fontWeight: 700, mb: 2 }}>
        Budget &amp; Resources
      </Typography>
      <Grid container spacing={{ xs: 1.5, md: 2 }}>
        <Grid size={{ xs: 12 }}>
          <Paper
            elevation={0}
            sx={{
              p: { xs: 2, sm: 2.5, md: 3 },
              borderRadius: '12px',
              border: '1px solid #E2E8F0',
              borderLeft: { xs: '3px solid #1769AA', sm: '4px solid #1769AA' },
              boxShadow: '0 1px 3px rgba(16,42,67,0.06)',
              backgroundColor: '#FFFFFF',
            }}
          >
            <Typography variant="h6" sx={{ fontFamily: 'Inter', fontWeight: 700, mb: 2 }}>
              Training Budget
            </Typography>
            <Grid
              container
              columns={{ xs: 2, sm: 3, md: 5 }}
              spacing={{ xs: 1.5, sm: 2 }}
              sx={{ alignItems: 'stretch' }}
            >
              {budgetValues.map((item) => (
                <Grid size={{ xs: 1, sm: 1, md: 1 }} key={item.label}>
                  <Box sx={{ minWidth: 0, height: '100%', p: { xs: 1.25, sm: 1.5 }, borderRadius: '8px', backgroundColor: '#F1F5F9' }}>
                    <Typography variant="caption" color="text.secondary" sx={{ display: 'block', minHeight: { xs: '2.8em', md: '1.5em' }, fontWeight: 600, lineHeight: 1.4 }}>
                      {item.label}
                    </Typography>
                    <Typography variant="subtitle1" sx={{ mt: 0.5, fontWeight: 700, overflowWrap: 'anywhere' }}>
                      {item.value}
                    </Typography>
                  </Box>
                </Grid>
              ))}
            </Grid>
            <Typography variant="caption" color="text.secondary" sx={{ display: 'block', mt: 1.5 }}>
              End-to-end elapsed time includes workflow overhead and is reported separately from the training budget.
            </Typography>
          </Paper>
        </Grid>

        <Grid size={{ xs: 12 }}>
          <Typography variant="h6" sx={{ fontFamily: 'Inter', fontWeight: 700, mt: { xs: 1, md: 1.5 }, mb: 0.25 }}>
            Energy &amp; Carbon
          </Typography>
          <Typography variant="body2" color="text.secondary">
            Resource usage and emissions for this training run.
          </Typography>
        </Grid>

        {resourceCards.map((card) => (
          <Grid size={{ xs: 12, sm: 6 }} key={card.title} sx={{ display: 'flex' }}>
            <Paper
              elevation={0}
              sx={{
                height: '100%',
                width: '100%',
                p: { xs: 2, sm: 2.5 },
                borderRadius: '12px',
                border: '1px solid #E2E8F0',
                borderTop: `3px solid ${card.accent}`,
                boxShadow: '0 1px 3px rgba(16,42,67,0.06)',
                backgroundColor: '#FFFFFF',
                transition: 'transform 180ms ease, box-shadow 180ms ease',
                '&:hover': {
                  transform: 'translateY(-2px)',
                  boxShadow: '0 3px 8px rgba(16,42,67,0.12)',
                },
              }}
            >
              <Typography variant="overline" sx={{ fontWeight: 700, color: card.accent, letterSpacing: 0.6 }}>
                {card.title}
              </Typography>
              <Typography variant="h5" sx={{ fontFamily: 'Inter', fontWeight: 700, overflowWrap: 'anywhere', mb: 1 }}>
                {card.value}
              </Typography>
            </Paper>
          </Grid>
        ))}

      </Grid>
    </Box>
  );
}

export default BudgetResourcesCard;
