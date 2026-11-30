import { Box, Grid, Paper, Typography } from '@mui/material';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Label,
  Rectangle,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { formatDisplayValue, formatMetricScore, formatQuantity } from '../utils/resultsDisplay';

const CANDIDATE_COLOR = '#1769AA';
const SELECTED_COLOR = '#F59E0B';
const UNAVAILABLE_CARBON_STATUSES = new Set([
  'nan',
  'null',
  'undefined',
  'n/a',
  'na',
  'unavailable',
  'not available',
  'none',
]);

function candidateLabel(candidate) {
  return String(candidate.candidate_id ?? candidate.trial_id ?? 'Candidate');
}

function formatCandidateCategory(value) {
  return formatDisplayValue(value).replace(/[_-]+/g, ' ').replace(/\b[a-z]/g, (letter) => letter.toUpperCase());
}

function CandidateTooltip({ active, payload, isCarbon, isRegression }) {
  if (!active || !payload?.length) return null;

  const candidate = payload[0].payload;
  const value = isCarbon
    ? formatQuantity(candidate.carbon_gco2e, 'gCO2e')
    : formatMetricScore(candidate.validation_score, isRegression);

  return (
    <Paper
      elevation={4}
      sx={{
        p: 1.5,
        maxWidth: 300,
        border: '1px solid rgba(23,105,170,0.16)',
        borderRadius: 2,
      }}
    >
      <Typography variant="subtitle2" sx={{ fontWeight: 700, mb: 0.5 }}>
        Candidate details
      </Typography>
      <Typography variant="body2">Trial: {formatDisplayValue(candidate.trial_id)}</Typography>
      <Typography variant="body2">Source: {formatCandidateCategory(candidate.source)}</Typography>
      <Typography variant="body2">Fidelity: {formatCandidateCategory(candidate.fidelity)}</Typography>
      <Typography variant="body2">
        Model: {formatDisplayValue(candidate.estimator_name ?? candidate.model_family)}
      </Typography>
      {isCarbon ? (
        <Typography variant="body2">
          Carbon: {String(candidate.carbon_gco2e)} gCO2e
        </Typography>
      ) : (
        <Typography variant="body2">Validation score: {value}</Typography>
      )}
      {isCarbon && (
        <Typography variant="body2">
          Validation score: {formatMetricScore(candidate.validation_score, isRegression)}
        </Typography>
      )}
      <Typography variant="body2">Selected: {candidate.selected === true ? 'Yes' : 'No'}</Typography>
    </Paper>
  );
}

function CandidateChartCard({
  title,
  data,
  dataKey,
  unavailableMessage,
  isCarbon,
  isRegression,
}) {
  const chartHeight = Math.min(1500, Math.max(320, 90 + data.length * 28));
  const chartData = data.map((candidate) => ({
    ...candidate,
    chartLabel: candidateLabel(candidate),
  }));
  const longestLabelLength = chartData.reduce(
    (longest, candidate) => Math.max(longest, candidate.chartLabel.length),
    0,
  );
  const yAxisWidth = Math.max(126, Math.min(260, Math.ceil(longestLabelLength * 7 + 16)));
  const leftMargin = Math.min(64, Math.max(4, (longestLabelLength - 18) * 2));
  const lowerBound = Math.min(0, ...data.map((candidate) => candidate[dataKey]));
  const upperBound = Math.max(0, ...data.map((candidate) => candidate[dataKey]));
  const valueDomain = lowerBound === upperBound
    ? [lowerBound, lowerBound + 1]
    : [lowerBound, upperBound];

  return (
    <Grid size={{ xs: 12, md: 6 }} sx={{ minWidth: 0 }}>
      <Paper
        elevation={0}
        sx={{
          p: { xs: 2, sm: 2.5 },
          borderRadius: 2,
          border: '1px solid #E2E8F0',
          backgroundColor: '#FFFFFF',
        }}
      >
        <Typography variant="h5" sx={{ fontFamily: 'Inter', fontWeight: 700, mb: 1.5 }}>
          {title}
        </Typography>
        {data.length === 0 ? (
          <Box
            sx={{
              minHeight: 180,
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'center',
            }}
          >
            <Typography variant="body2" color="text.secondary">
              {unavailableMessage}
            </Typography>
          </Box>
        ) : (
          <Box sx={{ width: '100%', minWidth: 0, height: chartHeight }}>
            <ResponsiveContainer width="100%" height="100%">
              <BarChart
                data={chartData}
                layout="vertical"
                margin={{ top: 8, right: 16, bottom: 24, left: leftMargin }}
                barCategoryGap="24%"
              >
                <CartesianGrid horizontal={false} stroke="#EDF2F7" />
                <XAxis
                  type="number"
                  dataKey={dataKey}
                  tick={{ fontSize: 11, fill: '#64748B' }}
                  tickLine={{ stroke: '#94A3B8' }}
                  axisLine={{ stroke: '#94A3B8' }}
                  domain={valueDomain}
                >
                  <Label
                    value={isCarbon ? 'Candidate carbon (gCO2e)' : 'Validation score'}
                    position="insideBottom"
                    offset={-16}
                    fill="#64748B"
                    fontSize={12}
                  />
                </XAxis>
                <YAxis
                  type="category"
                  dataKey="chartLabel"
                  width={yAxisWidth}
                  tick={{ fontSize: 12, fill: '#64748B' }}
                  tickLine={false}
                  axisLine={{ stroke: '#CBD5E1' }}
                  interval={0}
                />
                <Tooltip
                  content={<CandidateTooltip isCarbon={isCarbon} isRegression={isRegression} />}
                  cursor={{ fill: 'rgba(23,105,170,0.06)' }}
                />
                <Bar
                  dataKey={dataKey}
                  radius={[0, 6, 6, 0]}
                  maxBarSize={24}
                  isAnimationActive={false}
                  shape={(shapeProps) => (
                    <Rectangle
                      {...shapeProps}
                      fill={shapeProps.payload?.selected === true
                        ? SELECTED_COLOR
                        : CANDIDATE_COLOR}
                    />
                  )}
                />
              </BarChart>
            </ResponsiveContainer>
          </Box>
        )}
        {data.length > 0 && (
          <Box sx={{ display: 'flex', flexWrap: 'wrap', gap: 2, mt: 0.5 }}>
            <Box sx={{ display: 'flex', alignItems: 'center', gap: 0.75 }}>
              <Box sx={{ width: 10, height: 10, borderRadius: '50%', bgcolor: CANDIDATE_COLOR }} />
              <Typography variant="caption" color="text.secondary">Candidate</Typography>
            </Box>
            {chartData.some((candidate) => candidate.selected === true) && (
              <Box sx={{ display: 'flex', alignItems: 'center', gap: 0.75 }}>
                <Box sx={{ width: 10, height: 10, borderRadius: '50%', bgcolor: SELECTED_COLOR }} />
                <Typography variant="caption" color="text.secondary">Selected candidate</Typography>
              </Box>
            )}
          </Box>
        )}
      </Paper>
    </Grid>
  );
}

function CandidateCharts({ candidates, taskType, metric }) {
  const candidateList = Array.isArray(candidates) ? candidates : [];
  const isRegression = String(taskType ?? '').toLowerCase() === 'regression'
    || String(metric ?? '').toLowerCase() === 'r2';
  const validationCandidates = candidateList
    .filter((candidate) => Number.isFinite(candidate.validation_score))
    .sort((left, right) => right.validation_score - left.validation_score);
  const carbonCandidates = candidateList.filter((candidate) => {
    const status = String(candidate.carbon_status ?? '').trim().toLowerCase();
    return Number.isFinite(candidate.carbon_gco2e)
      && (!status || !UNAVAILABLE_CARBON_STATUSES.has(status));
  });

  return (
    <Grid container spacing={3} sx={{ mt: 0.25 }}>
      <CandidateChartCard
        title="Validation Score by Candidate"
        data={validationCandidates}
        dataKey="validation_score"
        unavailableMessage="No candidates have a valid validation score."
        isRegression={isRegression}
      />
      <CandidateChartCard
        title="Candidate Carbon Usage"
        data={carbonCandidates}
        dataKey="carbon_gco2e"
        unavailableMessage="No candidates have a valid candidate-stage carbon value."
        isCarbon
        isRegression={isRegression}
      />
    </Grid>
  );
}

export default CandidateCharts;
