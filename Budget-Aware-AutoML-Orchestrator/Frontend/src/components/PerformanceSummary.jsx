import { Box, Grid, Paper, Typography } from '@mui/material';
import {
  firstAvailableValue,
  formatMetricScore,
  formatPercentage,
  formatSeconds,
} from '../utils/resultsDisplay';

function PerformanceSummary({ results }) {
  const summary = results.comparison?.summary ?? {};
  const resources = results.comparison?.resources ?? {};
  const taskType = String(
    firstAvailableValue(summary.resolved_task_type, results.resolved_task_type, results.task_type) ?? '',
  ).toLowerCase();
  const metricName = String(
    firstAvailableValue(summary.metric_name, results.metric_used, results.validation_metric) ?? '',
  ).toLowerCase();
  const isRegression = taskType === 'regression' || metricName === 'r2';
  const metricLabel = isRegression ? 'R²' : 'Accuracy';
  const validationScore = firstAvailableValue(summary.validation_score, results.validation_score);
  const testScore = firstAvailableValue(summary.test_score, results.test_score, results.score);
  const metrics = [
    {
      label: 'Validation — Used for Model Selection',
      metric: metricLabel,
      value: formatMetricScore(validationScore, isRegression),
      detail: 'Validation results are used during model selection.',
      color: '#1769AA',
    },
    {
      label: 'Held-out Test — Final Evaluation',
      metric: metricLabel,
      value: formatMetricScore(testScore, isRegression),
      detail: 'Held-out test results are for final evaluation only.',
      color: '#102A43',
    },
  ];
  const timings = [
    {
      label: 'Search time',
      value: firstAvailableValue(summary.search_time, results.search_time, results.flaml_search_time),
    },
    {
      label: 'Training compute time',
      value: firstAvailableValue(summary.training_time, results.training_compute_time, results.training_time),
    },
    {
      label: 'Final refit time',
      value: firstAvailableValue(summary.final_refit_time, results.final_training_time),
    },
    {
      label: 'End-to-end elapsed time',
      value: firstAvailableValue(summary.end_to_end_time, results.end_to_end_elapsed_time),
    },
  ];
  const utilization = [
    {
      label: 'CPU usage',
      value: firstAvailableValue(resources.cpu_usage_percent, results.cpu_usage),
    },
    {
      label: 'RAM usage',
      value: firstAvailableValue(resources.ram_usage_percent, results.ram_usage),
    },
  ];

  return (
    <Box sx={{ mt: { xs: 3, md: 4 } }}>
      <Typography variant="h5" sx={{ fontFamily: 'Inter', fontWeight: 700, mb: 2 }}>
        Performance
      </Typography>
      <Grid container spacing={{ xs: 1.5, md: 2 }} sx={{ alignItems: 'stretch' }}>
        {metrics.map((item) => (
          <Grid size={{ xs: 12, md: 6 }} key={item.label} sx={{ display: 'flex' }}>
            <Paper
              elevation={0}
              sx={{
                height: '100%',
                width: '100%',
                minHeight: { xs: 190, sm: 210 },
                p: { xs: 2.25, sm: 3 },
                display: 'flex',
                flexDirection: 'column',
                borderRadius: '12px',
                border: '1px solid #E2E8F0',
                borderTop: `3px solid ${item.color}`,
                boxShadow: '0 1px 3px rgba(16,42,67,0.06)',
                backgroundColor: '#FFFFFF',
              }}
            >
              <Typography
                variant="overline"
                sx={{
                  minHeight: { sm: '2.9em' },
                  lineHeight: 1.45,
                  fontWeight: 700,
                  color: item.color,
                  letterSpacing: 0.6,
                }}
              >
                {item.label}
              </Typography>
              <Typography variant="h6" color="text.secondary" sx={{ mt: 0.75 }}>
                {item.metric}
              </Typography>
              <Typography variant="h3" sx={{ fontFamily: 'Inter', fontWeight: 700, lineHeight: 1.2, overflowWrap: 'anywhere', color: item.color, mt: 0.25 }}>
                {item.value}
              </Typography>
              <Typography variant="body2" color="text.secondary" sx={{ mt: 'auto', pt: 1.5, lineHeight: 1.6 }}>
                {item.detail}
              </Typography>
            </Paper>
          </Grid>
        ))}

        <Grid size={{ xs: 12 }}>
          <Paper
            elevation={0}
            sx={{
              p: { xs: 2, sm: 2.5 },
              borderRadius: '12px',
              border: '1px solid #E2E8F0',
              boxShadow: '0 1px 3px rgba(16,42,67,0.06)',
              backgroundColor: '#FFFFFF',
            }}
          >
            <Typography variant="h6" sx={{ fontFamily: 'Inter', fontWeight: 700, mb: 2 }}>
              Timing
            </Typography>
            <Grid container columns={{ xs: 2, sm: 4 }} spacing={{ xs: 1.5, sm: 2 }} sx={{ alignItems: 'stretch' }}>
              {timings.map((item) => (
                <Grid size={{ xs: 1, sm: 1 }} key={item.label}>
                  <Box sx={{ minWidth: 0, height: '100%', p: { xs: 1.25, sm: 1.5 }, borderRadius: '8px', backgroundColor: '#F0F7FF' }}>
                    <Typography variant="caption" color="text.secondary" sx={{ display: 'block', minHeight: { xs: '2.8em', sm: '1.5em' }, fontWeight: 600, lineHeight: 1.4 }}>
                      {item.label}
                    </Typography>
                    <Typography variant="h6" sx={{ mt: 0.5, fontWeight: 700, color: 'text.primary', overflowWrap: 'anywhere' }}>
                      {formatSeconds(item.value)}
                    </Typography>
                  </Box>
                </Grid>
              ))}
            </Grid>
            <Grid
              container
              spacing={1.5}
              sx={{
                mt: { xs: 2, sm: 2.5 },
                pt: { xs: 2, sm: 2.5 },
                borderTop: '1px solid rgba(23,105,170,0.12)',
              }}
            >
              {utilization.map((item) => (
                <Grid size={{ xs: 6 }} key={item.label}>
                  <Box sx={{ minWidth: 0, px: { xs: 1, sm: 1.5 } }}>
                    <Typography variant="caption" color="text.secondary" sx={{ display: 'block', fontWeight: 600 }}>
                      {item.label}
                    </Typography>
                    <Typography variant="h6" sx={{ mt: 0.25, fontWeight: 700, color: 'primary.dark' }}>
                      {formatPercentage(item.value)}
                    </Typography>
                  </Box>
                </Grid>
              ))}
            </Grid>
          </Paper>
        </Grid>
      </Grid>
    </Box>
  );
}

export default PerformanceSummary;
