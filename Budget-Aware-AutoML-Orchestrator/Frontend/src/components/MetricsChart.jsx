import { Box, Typography, Paper, Grid } from '@mui/material';
import {
  BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer,
  PieChart, Pie, Cell, Legend,
} from 'recharts';
import { firstAvailableValue } from '../utils/resultsDisplay';

const GRADIENTS = {
  indigo: ['#1769AA'],
  pink: ['#3182CE'],
  green: ['#16A34A'],
};

function ChartCard({ title, children, unavailable = false }) {
  return (
    <Grid size={{ xs: 12, md: 6 }}>
      <Paper elevation={0} sx={{ p: 3, borderRadius: '12px', border: '1px solid #E2E8F0', boxShadow: '0 1px 3px rgba(16,42,67,0.06)' }}>
        <Typography variant="h6" sx={{ fontFamily: 'Inter', mb: 2 }}>
          {title}
        </Typography>
        <Box sx={{ height: 280 }}>
          {unavailable ? (
            <Box sx={{ height: '100%', display: 'flex', alignItems: 'center', justifyContent: 'center' }}>
              <Typography variant="body2" color="text.secondary">
                Unavailable
              </Typography>
            </Box>
          ) : (
            <ResponsiveContainer width="100%" height="100%">
              {children}
            </ResponsiveContainer>
          )}
        </Box>
      </Paper>
    </Grid>
  );
}

function MetricsChart({ results }) {
  if (!results) return null;

  const resourceData = [
    {
      name: 'CPU',
      value: firstAvailableValue(results.comparison?.resources?.cpu_usage_percent, results.cpu_usage),
    },
    {
      name: 'RAM',
      value: firstAvailableValue(results.comparison?.resources?.ram_usage_percent, results.ram_usage),
    },
  ].filter((entry) => typeof entry.value === 'number' && Number.isFinite(entry.value));

  const splitData = [
    { name: 'Train', value: results.train_samples ?? 0, color: GRADIENTS.indigo[0] },
    { name: 'Validation', value: results.validation_samples ?? 0, color: GRADIENTS.pink[0] },
    { name: 'Test', value: results.test_samples ?? 0, color: GRADIENTS.green[0] },
  ];
  const splitTotal = splitData.reduce((total, entry) => total + entry.value, 0);
  const formatSamples = (value) => Number(value).toLocaleString();
  const formatPercentage = (value) => splitTotal ? `${((value / splitTotal) * 100).toFixed(1)}%` : '0.0%';
  const splitTooltip = ({ active, payload }) => {
    if (!active || !payload?.length) return null;
    const entry = payload[0].payload;
    return (
      <Box sx={{ p: 1.5, borderRadius: 2, bgcolor: 'rgba(255,255,255,0.96)', border: '1px solid rgba(23,105,170,0.15)', boxShadow: '0 8px 24px rgba(16,42,67,0.12)' }}>
        <Typography variant="body2" sx={{ fontWeight: 700, color: entry.color }}>
          {entry.name}
        </Typography>
        <Typography variant="caption" color="text.secondary">
          {formatSamples(entry.value)} samples ({formatPercentage(entry.value)})
        </Typography>
      </Box>
    );
  };
  const splitLegend = ({ payload }) => (
    <Box sx={{ display: 'flex', justifyContent: 'center', flexWrap: 'wrap', gap: 1.5, pt: 1 }}>
      {payload?.map((entry) => (
        <Box key={entry.value} sx={{ display: 'flex', alignItems: 'center', gap: 0.5 }}>
          <Box sx={{ width: 9, height: 9, borderRadius: '50%', bgcolor: entry.color }} />
          <Typography variant="caption" color="text.secondary">
            {entry.value} — {formatSamples(splitData.find((item) => item.name === entry.value)?.value ?? 0)}
          </Typography>
        </Box>
      ))}
    </Box>
  );

  return (
    <Grid container spacing={3}>
      <ChartCard title="CPU vs RAM Usage" unavailable={resourceData.length === 0}>
        {resourceData.length > 0 && <BarChart data={resourceData}>
          <CartesianGrid strokeDasharray="3 3" stroke="rgba(23,105,170,0.08)" />
          <XAxis dataKey="name" tick={{ fontSize: 13, fill: '#64748B' }} />
          <YAxis tick={{ fontSize: 13, fill: '#64748B' }} />
          <Tooltip contentStyle={{ borderRadius: 12, border: '1px solid rgba(23,105,170,0.15)' }} />
          <Bar dataKey="value" fill="#1769AA" radius={[8, 8, 0, 0]} barSize={80} />
        </BarChart>}
      </ChartCard>

      <ChartCard title="Dataset Split">
        <PieChart>
          <Pie
            data={splitData}
            dataKey="value"
            nameKey="name"
            cx="50%"
            cy="50%"
            innerRadius={70}
            outerRadius={110}
            paddingAngle={4}
          >
            {splitData.map((entry) => (
              <Cell key={entry.name} fill={entry.color} />
            ))}
          </Pie>
          <Tooltip content={splitTooltip} />
          <Legend content={splitLegend} />
        </PieChart>
      </ChartCard>
    </Grid>
  );
}

export default MetricsChart;
