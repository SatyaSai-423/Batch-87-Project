import { useState, useEffect } from 'react';
import { Box, Typography, Container, Paper, Button, Alert } from '@mui/material';
import { Inbox } from 'lucide-react';
import { Link } from 'react-router-dom';
import ResultsCard from '../components/ResultsCard';
import MetricsChart from '../components/MetricsChart';
import ResultsHeader from '../components/ResultsHeader';
import MLflowDetails from '../components/MLflowDetails';
import PerformanceSummary from '../components/PerformanceSummary';
import BudgetResourcesCard from '../components/BudgetResourcesCard';
import CandidateComparison from '../components/CandidateComparison';
import CandidateCharts from '../components/CandidateCharts';
import ParetoChart from '../components/ParetoChart';

function Results() {
  const [results, setResults] = useState(null);
  const [context, setContext] = useState(null);
  const [experimentId, setExperimentId] = useState('');
  const [restoreError, setRestoreError] = useState('');

  useEffect(() => {
    window.scrollTo({ top: 0, left: 0, behavior: 'auto' });
  }, []);

  useEffect(() => {
    const savedResults = sessionStorage.getItem('trainResults');
    const savedContext = sessionStorage.getItem('trainContext');
    if (!savedResults) return;

    try {
      const restoredResults = JSON.parse(savedResults);
      const restoredContext = savedContext ? JSON.parse(savedContext) : {};
      setResults(restoredResults);
      setContext(restoredContext);

      setExperimentId(restoredResults.experiment_id ?? '');
    } catch (error) {
      setRestoreError(error.message || 'Could not restore this training result.');
    }
  }, []);

  const displayedTimeBudget = results?.time_budget ?? context?.time_budget;
  const selectionMethod = results?.final_selection_method
    ?? results?.comparison?.summary?.selection_method;
  const candidates = selectionMethod === 'flaml_budget_constrained'
    ? results?.comparison?.candidates?.filter((candidate) => candidate.source !== 'flaml')
    : results?.comparison?.candidates;

  if (!results) {
    return (
      <Container maxWidth="xl" sx={{ py: 4 }}>
        {restoreError && <Alert severity="error" sx={{ mb: 2 }}>{restoreError}</Alert>}
        <Paper
          elevation={0}
          sx={{ p: 6, borderRadius: '12px', border: '1px solid #E2E8F0', boxShadow: '0 1px 3px rgba(16,42,67,0.06)', textAlign: 'center' }}
        >
          <Box
            sx={{
              width: 72, height: 72, mx: 'auto', mb: 2, borderRadius: '50%',
              backgroundColor: '#EAF3FC',
              display: 'flex', alignItems: 'center', justifyContent: 'center',
            }}
          >
            <Inbox size={32} color="#1769AA" />
          </Box>
          <Typography variant="h6" sx={{ fontFamily: 'Inter' }}>
            No results yet
          </Typography>
          <Typography variant="body2" color="text.secondary" sx={{ mb: 2 }}>
            Train a model first to see results here.
          </Typography>
          <Button component={Link} to="/upload" variant="contained" sx={{ backgroundColor: '#1769AA' }}>
            Go to Upload
          </Button>
        </Paper>
      </Container>
    );
  }

  return (
    <Container
      maxWidth="xl"
      sx={{
        py: { xs: 2.5, sm: 3 },
        animation: 'resultsPageFade 320ms ease-out',
        '@keyframes resultsPageFade': {
          from: { opacity: 0, transform: 'translateY(8px)' },
          to: { opacity: 1, transform: 'translateY(0)' },
        },
      }}
    >
      <ResultsHeader
        results={results}
        context={context}
        displayedTimeBudget={displayedTimeBudget}
      />

      <ResultsCard results={results} experimentId={experimentId} />

      <PerformanceSummary results={results} />

      <BudgetResourcesCard results={results} />

      <CandidateComparison
        candidates={candidates}
        candidateOrdering={results.comparison?.candidate_ordering}
        taskType={
          results.comparison?.summary?.resolved_task_type
          ?? results.resolved_task_type
          ?? results.task_type
        }
        metric={
          results.comparison?.summary?.metric_name
          ?? results.metric_used
          ?? results.validation_metric
        }
        paretoSummary={results.comparison?.pareto}
      />

      <CandidateCharts
        candidates={candidates}
        taskType={
          results.comparison?.summary?.resolved_task_type
          ?? results.resolved_task_type
          ?? results.task_type
        }
        metric={
          results.comparison?.summary?.metric_name
          ?? results.metric_used
          ?? results.validation_metric
        }
      />

      <ParetoChart
        candidates={candidates}
        pareto={results.comparison?.pareto}
        taskType={
          results.comparison?.summary?.resolved_task_type
          ?? results.resolved_task_type
          ?? results.task_type
        }
        metric={
          results.comparison?.summary?.metric_name
          ?? results.metric_used
          ?? results.validation_metric
        }
      />

      <MLflowDetails results={results} experimentId={experimentId} />

      <Box sx={{ mt: 4 }}>
        <MetricsChart results={results} />
      </Box>
    </Container>
  );
}

export default Results;
