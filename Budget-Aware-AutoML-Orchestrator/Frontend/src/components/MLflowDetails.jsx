import { Box, Paper, Typography, Chip, Grid, Button } from '@mui/material';
import { FlaskConical, History as HistoryIcon } from 'lucide-react';
import { Link } from 'react-router-dom';

function MLflowDetails({ results, experimentId }) {
  return (
    <Paper
      elevation={0}
      sx={{
        mt: 3,
        p: { xs: 2.5, sm: 3 },
        borderRadius: '12px',
        border: '1px solid #E2E8F0',
        backgroundColor: '#FFFFFF',
        boxShadow: '0 1px 3px rgba(16,42,67,0.06)',
      }}
    >
      <Box sx={{ display: 'flex', alignItems: 'center', gap: 1, mb: 0.75 }}>
        <FlaskConical size={21} color="#1769AA" />
        <Typography variant="h6" sx={{ fontWeight: 700 }}>Experiment tracking</Typography>
        <Chip label="MLflow" size="small" color="primary" variant="outlined" />
      </Box>
      <Typography variant="body2" color="text.secondary" sx={{ mb: 2 }}>
        Successful training runs are submitted to MLflow for experiment tracking. MySQL backs application history; MLflow logging is best effort and does not interrupt training.
      </Typography>
      <Grid container spacing={1.5}>
        {[
          { label: 'Experiment ID', value: experimentId || 'Not available' },
          { label: 'MLflow experiment', value: results.mlflow_tracking?.experiment_name ?? 'Not available' },
          { label: 'MLflow experiment ID', value: results.mlflow_tracking?.experiment_id ?? 'Not available' },
          { label: 'MLflow run ID', value: results.mlflow_tracking?.run_id ?? 'Not available' },
        ].map((item) => (
          <Grid size={{ xs: 12, sm: 6, md: 4, lg: 3 }} key={item.label}>
            <Box sx={{ minWidth: 0, p: 1.5, height: '100%', borderRadius: 2.5, bgcolor: 'rgba(255,255,255,0.76)' }}>
              <Typography variant="caption" color="text.secondary" sx={{ display: 'block', fontWeight: 600 }}>
                {item.label}
              </Typography>
              <Typography variant="body2" sx={{ fontWeight: 700, overflowWrap: 'anywhere' }}>
                {item.value}
              </Typography>
            </Box>
          </Grid>
        ))}
      </Grid>
      <Button
        component={Link}
        to="/history"
        size="small"
        startIcon={<HistoryIcon size={16} />}
        sx={{ mt: 1.5 }}
      >
        View experiment history
      </Button>
    </Paper>
  );
}

export default MLflowDetails;
