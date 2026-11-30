import { memo, useEffect, useState } from 'react';
import { Box, Typography, Paper, Button, Slider, CircularProgress, LinearProgress, Alert } from '@mui/material';
import { Cpu, Clock, Play } from 'lucide-react';

const budgetMarks = [1, 60, 120, 180, 240, 300];

function valueLabel(value) {
  return `${value}s`;
}

function TrainingCard({ timeBudget, setTimeBudget, onTrain, training, disabled, error }) {
  const [elapsedSeconds, setElapsedSeconds] = useState(0);

  useEffect(() => {
    if (!training) {
      setElapsedSeconds(0);
      return undefined;
    }

    const startedAt = Date.now();
    const timer = window.setInterval(() => {
      setElapsedSeconds(Math.floor((Date.now() - startedAt) / 1000));
    }, 1000);

    return () => window.clearInterval(timer);
  }, [training]);

  return (
    <Paper
      elevation={0}
      sx={{
        p: 4,
        borderRadius: '12px',
        border: '1px solid #E2E8F0',
        boxShadow: '0 1px 3px rgba(16,42,67,0.06)',
        backgroundColor: '#FFFFFF',
      }}
    >
      <Box sx={{ display: 'flex', alignItems: 'center', gap: 1, mb: 3 }}>
        <Cpu size={22} color="#1769AA" />
        <Typography variant="h6" sx={{ fontFamily: 'Inter' }}>
          Training Configuration
        </Typography>
      </Box>

      <Box sx={{ display: 'flex', alignItems: 'center', gap: 1, mb: 1 }}>
        <Clock size={18} color="#1769AA" />
        <Typography variant="body2" sx={{ fontWeight: 600, color: 'text.secondary' }}>
          Time Budget: <Box component="span" sx={{ color: 'primary.main', fontWeight: 700 }}>{timeBudget}s</Box>
        </Typography>
      </Box>

      <Slider
        value={timeBudget}
        onChange={(_, v) => setTimeBudget(Math.round(v))}
        step={1}
        marks={budgetMarks.map((v) => ({ value: v, label: `${v}s` }))}
        min={1}
        max={300}
        disabled={training || disabled}
        valueLabelDisplay="auto"
        valueLabelFormat={valueLabel}
        sx={{
          '& .MuiSlider-track': { backgroundColor: '#1769AA', border: 'none' },
          '& .MuiSlider-thumb': { width: 22, height: 22, bgcolor: '#1769AA' },
          '& .MuiSlider-rail': { bgcolor: 'rgba(23,105,170,0.15)' },
        }}
      />

      <Box sx={{ mt: 3, minHeight: 156 }}>
        <Box
          sx={{
            minHeight: 88,
            mb: 2,
            p: 2,
            borderRadius: 3,
            backgroundColor: training ? '#F0F7FF' : 'transparent',
            opacity: training ? 1 : 0,
            transform: training ? 'translateY(0)' : 'translateY(6px)',
            transition: 'opacity 240ms ease, transform 240ms ease, background 240ms ease',
            pointerEvents: 'none',
          }}
        >
          <Box sx={{ display: 'flex', justifyContent: 'space-between', gap: 2, mb: 1 }}>
            <Typography variant="body2" sx={{ fontWeight: 600, fontFamily: 'Inter' }}>
              Searching candidate models
            </Typography>
            <Typography variant="body2" color="text.secondary" sx={{ whiteSpace: 'nowrap' }}>
              {elapsedSeconds}s elapsed
            </Typography>
          </Box>
          <LinearProgress
            variant="indeterminate"
            sx={{
              height: 7,
              borderRadius: 999,
              bgcolor: 'rgba(23,105,170,0.12)',
              '& .MuiLinearProgress-bar': {
                borderRadius: 999,
                backgroundColor: '#1769AA',
              },
            }}
          />
        </Box>

        <Button
          variant="contained"
          fullWidth
          disabled={disabled || training}
          onClick={onTrain}
          startIcon={training ? <CircularProgress size={18} color="inherit" /> : <Play size={18} />}
          sx={{
            width: '100%',
            minHeight: 48,
            fontSize: '1rem',
            backgroundColor: '#1769AA',
            boxShadow: '0 2px 6px rgba(16,42,67,0.16)',
            transition: 'box-shadow 220ms ease, transform 160ms ease, background 220ms ease',
            '&:hover': { boxShadow: '0 3px 8px rgba(16,42,67,0.2)' },
            '&:active': { transform: 'scale(0.99)' },
            '&:disabled': { background: 'rgba(23,105,170,0.2)' },
          }}
        >
          {training ? 'Searching best model...' : 'Train Model'}
        </Button>
      </Box>

      {error && (
        <Alert severity="error" sx={{ mt: 2, borderRadius: 3 }}>
          {error}
        </Alert>
      )}
    </Paper>
  );
}

export default memo(TrainingCard);
