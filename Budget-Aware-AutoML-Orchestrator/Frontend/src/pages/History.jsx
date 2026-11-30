import { useState, useEffect } from 'react';
import { Container, Typography, Box, Alert, CircularProgress } from '@mui/material';
import { Database } from 'lucide-react';
import HistoryTable from '../components/HistoryTable';
import { getHistory } from '../services/api';

function History() {
  const [experiments, setExperiments] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');

  useEffect(() => {
    let cancelled = false;
    (async () => {
      try {
        const data = await getHistory();
        if (!Array.isArray(data)) {
          throw new Error('The backend returned an invalid experiment history response.');
        }
        if (!cancelled) {
          setExperiments(data);
          setLoading(false);
        }
      } catch {
        if (!cancelled) {
          setError('Unable to load experiment history from the backend.');
          setLoading(false);
        }
      }
    })();
    return () => { cancelled = true; };
  }, []);

  return (
    <Container maxWidth="xl" sx={{ py: 4 }}>
      <Box sx={{ display: 'flex', alignItems: 'center', gap: 1.5, mb: 1 }}>
        <Database size={28} color="#1769AA" />
        <Typography variant="h4" sx={{ fontFamily: 'Inter', fontWeight: 700 }}>
          Experiment History
        </Typography>
      </Box>
      <Typography variant="body1" color="text.secondary" sx={{ mb: 3 }}>
        All your training runs in one place — searchable, sortable, and filterable.
      </Typography>

      {loading ? (
        <Box sx={{ display: 'flex', justifyContent: 'center', py: 6 }}>
          <CircularProgress sx={{ color: 'primary.main' }} />
        </Box>
      ) : error ? (
        <Alert severity="error" sx={{ borderRadius: 3, mb: 2 }}>{error}</Alert>
      ) : (
        <HistoryTable experiments={experiments} />
      )}
    </Container>
  );
}

export default History;
