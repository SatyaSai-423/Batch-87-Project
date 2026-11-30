import { Box, Typography, Paper, Grid, Chip } from '@mui/material';
import { Trophy, Layers, Hash, BarChart3, FileText } from 'lucide-react';
import { firstAvailableValue, formatDisplayValue, formatProvenanceValue } from '../utils/resultsDisplay';

function ResultsCard({ results, experimentId }) {
  if (!results) return null;

  const summary = results.comparison?.summary ?? {};
  const selectedModel = summary.selected_model ?? {};
  const bestModel = formatDisplayValue(
    firstAvailableValue(
      results.final_model_name,
      selectedModel.name,
      results.best_model_name,
      results.best_model,
    ),
  );
  const taskType = String(
    firstAvailableValue(summary.resolved_task_type, results.resolved_task_type, results.task_type) ?? '',
  ).toLowerCase();
  const selectionMethod = firstAvailableValue(results.final_selection_method, summary.selection_method);
  const isBudgetConstrained = selectionMethod === 'flaml_budget_constrained';
  const isRegression = taskType === 'regression';
  const taskLabel = taskType === 'classification' || isRegression
    ? taskType.charAt(0).toUpperCase() + taskType.slice(1)
    : 'Not available';
  const modelFamily = firstAvailableValue(results.final_model_family, selectedModel.family);
  const selectedDetails = [
    {
      label: 'Model family',
      value: isBudgetConstrained && modelFamily === 'lightgbm' ? 'LightGBM' : modelFamily,
      icon: Layers,
      color: '#1769AA',
      tint: 'rgba(23,105,170,0.12)',
    },
    {
      label: 'Selected trial',
      value: firstAvailableValue(results.pareto_selected_trial, summary.selected_trial),
      icon: Hash,
      color: '#1769AA',
      tint: 'rgba(49,130,206,0.12)',
    },
    {
      label: 'Selected fidelity',
      value: firstAvailableValue(results.pareto_selected_fidelity, summary.selected_fidelity),
      icon: BarChart3,
      color: '#3182CE',
      tint: 'rgba(49,130,206,0.12)',
    },
    {
      label: 'Experiment ID',
      value: experimentId || results.experiment_id,
      icon: FileText,
      color: '#1769AA',
      tint: 'rgba(23,105,170,0.12)',
    },
  ];
  const modelParameters = firstAvailableValue(results.final_model_params, selectedModel.parameters);
  const bestParams = (
    modelParameters
    && typeof modelParameters === 'object'
    && !Array.isArray(modelParameters)
  ) ? Object.entries(modelParameters) : [];

  return (
    <Box>
      <Paper
        elevation={0}
        sx={{
          p: { xs: 2.5, sm: 3.5 },
          borderRadius: '12px',
          backgroundColor: '#F0F7FF',
          border: '1px solid #E2E8F0',
          boxShadow: '0 1px 3px rgba(16,42,67,0.06)',
          mb: 2.5,
        }}
      >
        <Box sx={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', gap: 2, flexWrap: 'wrap' }}>
          <Box sx={{ minWidth: 0 }}>
            <Typography variant="overline" color="text.secondary" sx={{ fontWeight: 700, letterSpacing: 1.2 }}>
              TRAINING COMPLETE
            </Typography>
            <Typography variant="h5" sx={{ fontWeight: 700, mt: 0.5 }}>
              Selected Model
            </Typography>
            <Typography
              variant="h4"
              sx={{
                display: 'inline-block',
                maxWidth: '100%',
                mt: 1,
                px: 1.25,
                py: 0.5,
                borderRadius: 2,
                border: '1px solid #D6E8F7',
                backgroundColor: '#EAF3FC',
                color: '#1769AA',
                fontSize: { xs: '1.875rem', sm: '2.25rem' },
                fontWeight: 700,
                lineHeight: 1.15,
                overflowWrap: 'anywhere',
              }}
            >
              {bestModel}
            </Typography>
          </Box>
          <Chip
            icon={<Trophy size={17} />}
            label={taskLabel}
            sx={{
              mt: 1,
              px: 0.75,
              fontWeight: 700,
              color: isRegression ? '#16A34A' : taskLabel === 'Classification' ? '#1769AA' : '#64748B',
              bgcolor: isRegression ? 'rgba(22,163,74,0.12)' : taskLabel === 'Classification' ? 'rgba(23,105,170,0.11)' : 'rgba(100,116,139,0.12)',
            }}
          />
        </Box>
        <Grid container spacing={1.5} sx={{ mt: 2, alignItems: 'stretch' }}>
          {selectedDetails.map((item) => {
            const Icon = item.icon;
            return (
              <Grid size={{ xs: 12, sm: 6, lg: 3 }} key={item.label} sx={{ display: 'flex' }}>
              <Box
                sx={{
                  display: 'flex',
                  alignItems: 'center',
                  gap: { xs: 1.5, sm: 1.75 },
                  minWidth: 0,
                  minHeight: 90,
                  width: '100%',
                  height: '100%',
                  p: { xs: 1.5, sm: 1.75 },
                  borderRadius: '10px',
                  border: '1px solid #E2E8F0',
                  backgroundColor: '#FFFFFF',
                }}
              >
                <Box
                  sx={{
                    width: { xs: 44, sm: 50 },
                    height: { xs: 44, sm: 50 },
                    flex: '0 0 auto',
                    display: 'grid',
                    placeItems: 'center',
                    borderRadius: '8px',
                    color: item.color,
                    bgcolor: item.tint,
                  }}
                >
                  <Icon size={24} strokeWidth={2.2} />
                </Box>
                <Box sx={{ minWidth: 0 }}>
                  <Typography variant="body2" color="text.secondary" sx={{ display: 'block', fontWeight: 500, lineHeight: 1.4, mb: 0.4 }}>
                    {item.label}
                  </Typography>
                  <Typography variant="subtitle1" sx={{ fontWeight: 700, color: 'text.primary', overflowWrap: 'anywhere', lineHeight: 1.4 }}>
                    {formatProvenanceValue(item.value)}
                  </Typography>
                </Box>
              </Box>
              </Grid>
            );
          })}
        </Grid>
      </Paper>

      <Paper
        elevation={0}
        sx={{
          mt: 3,
          p: { xs: 2.25, sm: 3 },
          borderRadius: '12px',
          border: '1px solid #E2E8F0',
          backgroundColor: '#FFFFFF',
          boxShadow: '0 1px 3px rgba(16,42,67,0.06)',
        }}
      >
        <Box sx={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 2, flexWrap: 'wrap', mb: 2 }}>
          <Box>
            <Typography variant="h5" sx={{ fontFamily: 'Inter', fontWeight: 700, mb: 0.25 }}>
              Best Hyperparameters
            </Typography>
            <Typography variant="body2" color="text.secondary">
              Final model: {bestModel}
            </Typography>
          </Box>
        </Box>

        {bestParams.length > 0 ? (
          <Box
            sx={{
              display: 'grid',
              gridTemplateColumns: { xs: 'minmax(0, 1fr)', sm: 'repeat(2, minmax(0, 1fr))' },
              columnGap: { xs: 0, sm: 1.5 },
              rowGap: 1,
            }}
          >
            {bestParams.map(([name, value]) => (
              <Box
                key={name}
                sx={{
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'space-between',
                  minWidth: 0,
                  minHeight: 60,
                  gap: { xs: 1.5, sm: 2 },
                  px: { xs: 1.5, sm: 1.75 },
                  py: 1,
                  borderRadius: '14px',
                  backgroundColor: '#F1F5F9',
                }}
              >
                <Typography
                  variant="body2"
                  color="text.secondary"
                  sx={{ minWidth: 0, flex: '1 1 45%', fontWeight: 500, overflowWrap: 'anywhere', lineHeight: 1.45 }}
                >
                  {name}
                </Typography>
                <Typography
                  variant="body2"
                  sx={{ minWidth: 0, flex: '1 1 55%', fontWeight: 700, color: 'text.primary', textAlign: 'right', overflowWrap: 'anywhere', lineHeight: 1.45 }}
                >
                  {typeof value === 'string' ? value : JSON.stringify(value)}
                </Typography>
              </Box>
            ))}
          </Box>
        ) : (
          <Typography variant="body2" color="text.secondary">
            The backend did not return final-model hyperparameters for this run.
          </Typography>
        )}
      </Paper>
    </Box>
  );
}

export default ResultsCard;
