import { useState, useMemo } from 'react';
import {
  Box, Typography, Paper, Table, TableBody, TableCell, TableContainer, TableHead, TableRow,
  TextField, MenuItem, InputAdornment,
} from '@mui/material';
import { Search, ArrowUp, ArrowDown, History as HistoryIcon, Inbox } from 'lucide-react';
import { formatTimestamp } from '../utils/formatTimestamp';

const columns = [
  { id: 'id', label: 'Row ID' },
  { id: 'experiment_id', label: 'Experiment ID' },
  { id: 'dataset_name', label: 'Dataset' },
  { id: 'target_column', label: 'Target' },
  { id: 'task_type', label: 'Task Type' },
  { id: 'metric_used', label: 'Metric' },
  { id: 'score', label: 'Score' },
  { id: 'best_model', label: 'Best Model' },
  { id: 'training_time', label: 'Training Time' },
  { id: 'cpu', label: 'CPU' },
  { id: 'ram', label: 'RAM' },
  { id: 'time_budget', label: 'Time Budget' },
  { id: 'train_samples', label: 'Train Samples' },
  { id: 'validation_samples', label: 'Validation Samples' },
  { id: 'test_samples', label: 'Test Samples' },
  { id: 'random_seed', label: 'Random Seed' },
  { id: 'timestamp', label: 'Timestamp' },
];

function HistoryTable({ experiments = [] }) {
  const [query, setQuery] = useState('');
  const [sortKey, setSortKey] = useState('timestamp');
  const [sortDir, setSortDir] = useState('desc');
  const [filterCol, setFilterCol] = useState('all');

  const filtered = useMemo(() => {
    let rows = [...experiments];
    if (query) {
      const q = query.toLowerCase();
      rows = rows.filter((r) =>
        columns.some((c) => String(r[c.id] ?? '').toLowerCase().includes(q))
      );
    }
    if (filterCol !== 'all') {
      rows = rows.filter((r) => r.best_model === filterCol);
    }
    rows.sort((a, b) => {
      const av = a[sortKey];
      const bv = b[sortKey];
      if (av == null) return 1;
      if (bv == null) return -1;
      if (typeof av === 'number' && typeof bv === 'number') {
        return sortDir === 'asc' ? av - bv : bv - av;
      }
      return sortDir === 'asc'
        ? String(av).localeCompare(String(bv))
        : String(bv).localeCompare(String(av));
    });
    return rows;
  }, [experiments, query, sortKey, sortDir, filterCol]);

  const modelOptions = useMemo(() => {
    const set = new Set(experiments.map((e) => e.best_model).filter(Boolean));
    return Array.from(set);
  }, [experiments]);

  const toggleSort = (key) => {
    if (sortKey === key) {
      setSortDir(sortDir === 'asc' ? 'desc' : 'asc');
    } else {
      setSortKey(key);
      setSortDir('desc');
    }
  };

  const formatValue = (row, id) => {
    const taskType = String(row.task_type ?? '').toLowerCase();
    const metricLabel = row.metric_used === 'r2' || taskType === 'regression'
      ? 'R²'
      : row.metric_used === 'accuracy' || taskType === 'classification'
        ? 'Accuracy'
        : row.metric_used ?? '—';
    const value = row[id];

    if (id === 'timestamp') return formatTimestamp(value);
    if (id === 'metric_used') return metricLabel;
    if (id === 'score' && value != null) {
      return metricLabel === 'Accuracy'
        ? `${(Number(value) * 100).toFixed(1)}%`
        : Number(value).toFixed(3);
    }
    if (id === 'training_time' && value != null) {
      return `${Number(value).toFixed(2)} s`;
    }
    if (['cpu', 'ram'].includes(id) && value != null) {
      return `${Number(value).toFixed(1)}%`;
    }
    if (id === 'time_budget' && value != null) return `${value} s`;
    if (['train_samples', 'validation_samples', 'test_samples'].includes(id) && value != null) {
      return Number(value).toLocaleString();
    }
    if (id === 'task_type' && value) return taskType[0].toUpperCase() + taskType.slice(1);
    return String(value ?? '—');
  };

  if (experiments.length === 0) {
    return (
      <Paper elevation={0} sx={{ p: 6, borderRadius: '12px', border: '1px solid #E2E8F0', boxShadow: '0 1px 3px rgba(16,42,67,0.06)', textAlign: 'center' }}>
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
          No experiments yet
        </Typography>
        <Typography variant="body2" color="text.secondary">
          Once you train models, your experiment history will appear here.
        </Typography>
      </Paper>
    );
  }

  return (
    <Box>
      <Box sx={{ display: 'flex', gap: 2, mb: 2, flexWrap: 'wrap' }}>
        <TextField
          placeholder="Search experiments..."
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          size="small"
          sx={{ flexGrow: 1, minWidth: 200 }}
          slotProps={{
            input: {
              startAdornment: (
                <InputAdornment position="start">
                  <Search size={18} color="#94A3B8" />
                </InputAdornment>
              ),
            },
          }}
        />
        <TextField
          select
          size="small"
          value={filterCol}
          onChange={(e) => setFilterCol(e.target.value)}
          sx={{ minWidth: 160 }}
          label="Filter by Model"
        >
          <MenuItem value="all">All Models</MenuItem>
          {modelOptions.map((m) => (
            <MenuItem key={m} value={m}>{m}</MenuItem>
          ))}
        </TextField>
      </Box>

      <TableContainer
        component={Paper}
        sx={{
          borderRadius: '12px',
          overflowX: 'auto',
          border: '1px solid #E2E8F0',
          boxShadow: '0 1px 3px rgba(16,42,67,0.06)',
        }}
      >
        <Table size="small" sx={{ minWidth: 1760 }}>
          <TableHead>
            <TableRow>
              {columns.map((col) => (
                <TableCell
                  key={col.id}
                  onClick={() => toggleSort(col.id)}
                  sx={{
                    cursor: 'pointer',
                    fontWeight: 700,
                    bgcolor: '#F1F5F9',
                    color: 'primary.main',
                    fontFamily: 'Inter',
                    userSelect: 'none',
                    whiteSpace: 'nowrap',
                    '&:hover': { bgcolor: '#EAF3FC' },
                  }}
                >
                  <Box sx={{ display: 'flex', alignItems: 'center', gap: 0.5 }}>
                    {col.label}
                    {sortKey === col.id && (
                      sortDir === 'asc' ? <ArrowUp size={14} /> : <ArrowDown size={14} />
                    )}
                  </Box>
                </TableCell>
              ))}
            </TableRow>
          </TableHead>
          <TableBody>
            {filtered.map((row, i) => (
              <TableRow
                key={row.experiment_id ?? i}
                sx={{
                  bgcolor: i % 2 === 0 ? '#FFFFFF' : 'transparent',
                  '&:hover': { bgcolor: 'rgba(23,105,170,0.04)' },
                }}
              >
                {columns.map((col) => (
                  <TableCell
                    key={col.id}
                    sx={{
                      color: 'text.secondary',
                      whiteSpace: ['dataset_name', 'target_column', 'best_model'].includes(col.id) ? 'normal' : 'nowrap',
                      minWidth: ['dataset_name', 'target_column', 'best_model'].includes(col.id) ? 150 : undefined,
                      maxWidth: ['dataset_name', 'target_column', 'best_model'].includes(col.id) ? 220 : undefined,
                      overflowWrap: 'anywhere',
                    }}
                  >
                    {formatValue(row, col.id)}
                  </TableCell>
                ))}
              </TableRow>
            ))}
            {filtered.length === 0 && (
              <TableRow>
                <TableCell colSpan={columns.length} sx={{ py: 5, textAlign: 'center' }}>
                  <Typography variant="body2" color="text.secondary">
                    No experiments match your search or model filter.
                  </Typography>
                </TableCell>
              </TableRow>
            )}
          </TableBody>
        </Table>
      </TableContainer>

      <Box sx={{ mt: 1.5, display: 'flex', alignItems: 'center', gap: 1 }}>
        <HistoryIcon size={16} color="#94A3B8" />
        <Typography variant="caption" color="text.secondary">
          Showing {filtered.length} of {experiments.length} experiments
        </Typography>
      </Box>
    </Box>
  );
}

export default HistoryTable;
