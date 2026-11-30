import { Box, Paper, Typography } from '@mui/material';
import {
  CartesianGrid,
  ResponsiveContainer,
  Scatter,
  ScatterChart,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import {
  formatDisplayValue,
  formatMetricScore,
  formatQuantity,
} from '../utils/resultsDisplay';

function ParetoPoint({ cx, cy, payload }) {
  const isFrontier = payload.pareto_frontier === true;
  const isSelected = payload.selected === true;
  const fill = isFrontier ? '#1769AA' : '#94A3B8';

  return (
    <g>
      {isSelected && (
        <circle
          cx={cx}
          cy={cy}
          r={10}
          fill="none"
          stroke="#F59E0B"
          strokeWidth={3}
        />
      )}
      <circle
        cx={cx}
        cy={cy}
        r={isFrontier ? 6 : 5}
        fill={fill}
        stroke="#FFFFFF"
        strokeWidth={1.5}
      />
    </g>
  );
}

function formatCandidateCategory(value) {
  return formatDisplayValue(value).replace(/[_-]+/g, ' ').replace(/\b[a-z]/g, (letter) => letter.toUpperCase());
}

function CandidateTooltip({ active, payload, isRegression }) {
  if (!active || !payload?.length) return null;

  const candidate = payload[0].payload;
  const isFrontier = candidate.pareto_frontier === true;
  const paretoStatus = isFrontier
    ? 'Frontier'
    : candidate.pareto_eligible === true
      ? 'Eligible'
      : candidate.pareto_eligible === false || candidate.pareto_frontier === false
        ? 'Not eligible'
        : 'Not available';
  const candidateMetric = String(candidate.metric_name ?? '').toLowerCase();
  const metricIsRegression = candidateMetric
    ? candidateMetric === 'r2'
    : isRegression;
  const metricLabel = metricIsRegression ? 'Validation R²' : 'Validation Accuracy';

  return (
    <Paper
      elevation={4}
      sx={{
        p: 1.5,
        maxWidth: 280,
        border: '1px solid rgba(23,105,170,0.16)',
        borderRadius: 2,
      }}
    >
      <Typography variant="subtitle2" sx={{ fontWeight: 700, mb: 0.75 }}>
        Candidate details
      </Typography>
      <Typography variant="body2">Trial: {formatDisplayValue(candidate.trial_id)}</Typography>
      <Typography variant="body2">Source: {formatCandidateCategory(candidate.source)}</Typography>
      <Typography variant="body2">Fidelity: {formatCandidateCategory(candidate.fidelity)}</Typography>
      <Typography variant="body2">Model: {formatDisplayValue(candidate.estimator_name)}</Typography>
      <Typography variant="body2">Family: {formatDisplayValue(candidate.model_family)}</Typography>
      <Typography variant="body2">
        {metricLabel}: {formatMetricScore(candidate.validation_score, metricIsRegression)}
      </Typography>
      <Typography variant="body2">
        Carbon: {formatQuantity(candidate.carbon_gco2e, candidate.carbon_unit)}
      </Typography>
      <Typography variant="body2">Pareto status: {paretoStatus}</Typography>
      <Typography variant="body2">
        Selected: {candidate.selected === true ? 'Yes' : candidate.selected === false ? 'No' : 'Not available'}
      </Typography>
    </Paper>
  );
}

function ParetoChart({ candidates, pareto, taskType, metric }) {
  const normalizedTask = String(taskType ?? '').toLowerCase();
  const normalizedMetric = String(metric ?? '').toLowerCase();
  const isRegression = normalizedTask === 'regression' || normalizedMetric === 'r2';
  const validationAxisLabel = isRegression ? 'Validation R²' : 'Validation Accuracy';
  const hasCandidates = Array.isArray(candidates) && candidates.length > 0;
  const chartData = hasCandidates
    ? candidates.filter((candidate) => (
      Number.isFinite(candidate.validation_score)
      && Number.isFinite(candidate.carbon_gco2e)
      && !['', 'unavailable', 'not available', 'n/a', 'na', 'null', 'undefined', 'none']
        .includes(String(candidate.carbon_status ?? '').trim().toLowerCase())
    ))
    : [];
  const chartHeight = Math.min(680, 460 + 24 * Math.log2(Math.max(1, chartData.length)));
  const unavailableMessage = pareto?.available !== true
    ? 'Pareto visualization unavailable for this run.'
    : !hasCandidates
      ? 'Pareto visualization unavailable for this run.'
      : 'Candidate carbon or validation data is unavailable for Pareto visualization.';

  if (pareto?.available !== true || chartData.length === 0) {
    return (
      <Paper
        elevation={0}
        sx={{
          mt: 3,
          p: { xs: 2, sm: 2.5 },
          borderRadius: 2,
          border: '1px solid #E2E8F0',
          backgroundColor: '#FFFFFF',
        }}
      >
        <Typography variant="h5" sx={{ fontFamily: 'Inter', fontWeight: 700, mb: 0.5 }}>
          Pareto: Validation Quality vs Carbon
        </Typography>
        <Typography variant="body2" color="text.secondary">
          Higher validation quality and lower carbon are preferred. Candidates on the Pareto frontier represent efficient quality–carbon trade-offs.
        </Typography>
        <Typography variant="body2" color="text.secondary" sx={{ mt: 1.5 }}>
          {unavailableMessage}
        </Typography>
      </Paper>
    );
  }

  return (
    <Paper
      elevation={0}
      sx={{
        mt: 3,
        p: { xs: 2, sm: 2.5 },
        borderRadius: 2,
        border: '1px solid #E2E8F0',
        backgroundColor: '#FFFFFF',
      }}
    >
      <Typography variant="h5" sx={{ fontFamily: 'Inter', fontWeight: 700, mb: 0.5 }}>
        Pareto: Validation Quality vs Carbon
      </Typography>
      <Typography variant="body2" color="text.secondary">
        Higher validation quality and lower carbon are preferred. Candidates on the Pareto frontier represent efficient quality–carbon trade-offs.
      </Typography>

      <Box sx={{ display: 'flex', flexWrap: 'wrap', gap: 2, mt: 1.5, mb: 0.5 }} aria-label="Chart legend">
        <Box sx={{ display: 'flex', alignItems: 'center', gap: 0.75 }}>
            <Box sx={{ width: 10, height: 10, borderRadius: '50%', bgcolor: '#94A3B8' }} />
          <Typography variant="caption">Candidate</Typography>
        </Box>
        <Box sx={{ display: 'flex', alignItems: 'center', gap: 0.75 }}>
          <Box sx={{ width: 10, height: 10, borderRadius: '50%', bgcolor: '#1769AA' }} />
          <Typography variant="caption">Pareto Frontier</Typography>
        </Box>
        <Box sx={{ display: 'flex', alignItems: 'center', gap: 0.75 }}>
          <Box sx={{ width: 13, height: 13, borderRadius: '50%', border: '3px solid #F59E0B' }} />
          <Typography variant="caption">Selected Candidate</Typography>
        </Box>
      </Box>

      <Box sx={{ width: '100%', minWidth: 0, height: chartHeight, mt: 1 }}>
        <ResponsiveContainer width="100%" height="100%">
          <ScatterChart margin={{ top: 16, right: 24, bottom: 20, left: 18 }}>
            <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
            <XAxis
              type="number"
              dataKey="carbon_gco2e"
              name="Carbon (gCO2e)"
              tick={{ fontSize: 12, fill: '#64748B' }}
              tickLine={{ stroke: '#94A3B8' }}
              axisLine={{ stroke: '#94A3B8' }}
              label={{
                value: 'Carbon (gCO2e)',
                position: 'insideBottom',
                offset: -12,
                fill: '#64748B',
              }}
            />
            <YAxis
              type="number"
              dataKey="validation_score"
              name={validationAxisLabel}
              tick={{ fontSize: 12, fill: '#64748B' }}
              tickLine={{ stroke: '#94A3B8' }}
              axisLine={{ stroke: '#94A3B8' }}
              label={{
                value: validationAxisLabel,
                angle: -90,
                position: 'insideLeft',
                fill: '#64748B',
              }}
            />
            <Tooltip
              content={<CandidateTooltip isRegression={isRegression} />}
              cursor={{ strokeDasharray: '3 3' }}
            />
            <Scatter
              name="Candidates"
              data={chartData}
              shape={(shapeProps) => <ParetoPoint {...shapeProps} />}
              isAnimationActive={false}
            />
          </ScatterChart>
        </ResponsiveContainer>
      </Box>

    </Paper>
  );
}

export default ParetoChart;
