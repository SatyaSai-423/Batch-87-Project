import { Box, Paper, Typography, Chip, Button } from '@mui/material';
import { Clock3, Database, RefreshCw, Target, Upload as UploadIcon } from 'lucide-react';
import { Link } from 'react-router-dom';
import ResultsPdfExport from './ResultsPdfExport';
import { firstAvailableValue, formatDisplayValue } from '../utils/resultsDisplay';

function ResultsHeader({ results, context, displayedTimeBudget }) {
  const taskType = firstAvailableValue(
    results.comparison?.summary?.resolved_task_type,
    results.resolved_task_type,
    results.task_type,
  );
  const budget = firstAvailableValue(displayedTimeBudget);
  const budgetLabel = typeof budget === 'number' && Number.isFinite(budget)
    ? `${budget}s`
    : formatDisplayValue(budget);

  return (
    <Paper
      elevation={0}
      sx={{
        p: { xs: 2.5, sm: 3.5 },
        mb: 3,
        borderRadius: '12px',
        backgroundColor: '#F0F7FF',
        border: '1px solid #E2E8F0',
        boxShadow: '0 1px 3px rgba(16,42,67,0.06)',
      }}
    >
      <Box sx={{ display: 'flex', justifyContent: 'space-between', gap: 2, alignItems: { xs: 'flex-start', md: 'center' }, flexDirection: { xs: 'column', md: 'row' } }}>
        <Box sx={{ minWidth: 0 }}>
          <Typography variant="overline" color="text.secondary" sx={{ fontFamily: 'Inter', fontWeight: 700, letterSpacing: 1.2 }}>
            Experiment Results
          </Typography>
          <Typography variant="h4" sx={{ fontFamily: 'Inter', fontWeight: 700, mb: 1, overflowWrap: 'anywhere' }}>
            Budget-Aware AutoML
          </Typography>
          <Box sx={{ display: 'flex', flexWrap: 'wrap', gap: 1 }}>
            <Chip icon={<Database size={15} />} label={results.dataset_name ?? context?.dataset ?? 'Dataset —'} sx={{ bgcolor: 'rgba(23,105,170,0.1)', color: '#1769AA', maxWidth: '100%' }} />
            <Chip icon={<Target size={15} />} label={`Target: ${results.target_column ?? context?.target_column ?? '—'}`} sx={{ bgcolor: 'rgba(49,130,206,0.1)', color: '#102A43', maxWidth: '100%' }} />
            <Chip icon={<Clock3 size={15} />} label={`Budget: ${budgetLabel}`} sx={{ bgcolor: 'rgba(49,130,206,0.1)', color: '#1769AA' }} />
            <Chip
              label={typeof taskType === 'string' ? taskType.toUpperCase() : 'Not available'}
              sx={{
                bgcolor: 'rgba(22,163,74,0.1)',
                color: '#16A34A',
                fontWeight: 600,
              }}
            />
          </Box>
        </Box>
        <Box sx={{ display: 'flex', flexWrap: 'wrap', gap: 1, flexShrink: 0 }}>
          <Button component={Link} to="/upload" variant="contained" startIcon={<RefreshCw size={17} />} sx={{ backgroundColor: '#1769AA' }}>
            Train Again
          </Button>
          <Button component={Link} to="/upload" variant="outlined" startIcon={<UploadIcon size={17} />} sx={{ borderColor: '#1769AA', color: '#1769AA' }}>
            Upload New Dataset
          </Button>
          <ResultsPdfExport
            results={results}
            context={context}
            displayedTimeBudget={displayedTimeBudget}
          />
        </Box>
      </Box>
    </Paper>
  );
}

export default ResultsHeader;
