import { Box, Typography, Grid, Paper, Button, Container } from '@mui/material';
import {
  UploadCloud, Wand2, Cpu, History, Sparkles, ArrowRight, ArrowDown,
  TrendingUp,
} from 'lucide-react';
import { Link } from 'react-router-dom';

const features = [
  { icon: UploadCloud, title: 'Upload CSV', desc: 'Drag-and-drop your dataset and get an instant preview.', gradient: '#1769AA' },
  { icon: Wand2, title: 'Automatic Preprocessing', desc: 'Smart cleaning — duplicates, types, and encoding handled.', gradient: '#3182CE' },
  { icon: Cpu, title: 'Budget-Aware Training', desc: 'Set a time budget and let AutoML find the best model.', gradient: '#102A43' },
  { icon: History, title: 'History & MLflow', desc: 'Review MySQL-backed training history and inspect tracked model experiments.', gradient: '#1769AA' },
];

const workflow = [
  { number: '01', icon: UploadCloud, color: '#1769AA', tint: 'rgba(23,105,170,0.1)', title: 'Upload Dataset', description: 'Choose a CSV and inspect its columns.', path: '/upload' },
  { number: '02', icon: Wand2, color: '#3182CE', tint: 'rgba(49,130,206,0.1)', title: 'Preprocess', description: 'Select a target and prepare features.', path: '/upload' },
  { number: '03', icon: Cpu, color: '#3182CE', tint: 'rgba(49,130,206,0.1)', title: 'Train AutoML', description: 'Set a search budget and train.', path: '/upload' },
  { number: '04', icon: TrendingUp, color: '#1769AA', tint: 'rgba(23,105,170,0.1)', title: 'View Results', description: 'Review the best model and metrics.', path: '/results' },
  { number: '05', icon: History, color: '#1769AA', tint: 'rgba(23,105,170,0.1)', title: 'Explore History', description: 'Compare prior runs and MLflow tracking.', path: '/history' },
];

function Dashboard() {
  return (
    <Container maxWidth="xl" sx={{ py: { xs: 2.5, md: 4 } }}>
      {/* Hero */}
      <Paper
        elevation={0}
        sx={{
          position: 'relative',
          overflow: 'hidden',
          p: { xs: 3, sm: 4.5, md: 7 },
          borderRadius: '12px',
          backgroundColor: '#102A43',
          border: '1px solid #0B1F33',
          boxShadow: '0 8px 24px rgba(16,42,67,0.12)',
          mb: { xs: 3.5, md: 5 },
        }}
      >
        <Box
          aria-hidden="true"
          sx={{
            position: 'absolute',
            top: { xs: -105, md: -145 },
            right: { xs: -85, md: 35 },
            width: { xs: 220, md: 330 },
            height: { xs: 220, md: 330 },
            borderRadius: '50%',
            backgroundColor: 'rgba(255,255,255,0.08)',
            border: '1px solid rgba(255,255,255,0.12)',
            pointerEvents: 'none',
          }}
        />
        <Box
          aria-hidden="true"
          sx={{
            position: 'absolute',
            bottom: { xs: -135, md: -190 },
            right: { xs: 65, md: 300 },
            width: { xs: 240, md: 390 },
            height: { xs: 240, md: 390 },
            borderRadius: '50%',
            backgroundColor: 'rgba(49,130,206,0.15)',
            border: '1px solid rgba(255,255,255,0.1)',
            pointerEvents: 'none',
          }}
        />
        <Box
          aria-hidden="true"
          sx={{
            position: 'absolute',
            top: '48%',
            right: { xs: -75, md: -35 },
            width: { xs: 150, md: 210 },
            height: { xs: 150, md: 210 },
            borderRadius: '50%',
            background: 'rgba(255,255,255,0.07)',
            border: '1px solid rgba(255,255,255,0.12)',
            pointerEvents: 'none',
          }}
        />

        <Box sx={{ position: 'relative', zIndex: 1, maxWidth: 780 }}>
          <Box sx={{ display: 'inline-flex', alignItems: 'center', gap: 0.75, px: 1.75, py: 0.75, borderRadius: 999, bgcolor: 'rgba(255,255,255,0.15)', border: '1px solid rgba(255,255,255,0.2)', mb: { xs: 2, md: 2.5 } }}>
            <Sparkles size={16} color="#fff" />
            <Typography variant="caption" sx={{ fontWeight: 700, color: '#fff', letterSpacing: 1 }}>
              TIME-BUDGETED MODEL SEARCH
            </Typography>
          </Box>
          <Typography
            variant="h2"
            sx={{
              fontFamily: 'Inter',
              fontWeight: 700,
              mb: 1.5,
              color: '#fff',
              letterSpacing: { xs: '-0.035em', md: '-0.045em' },
              lineHeight: 1.12,
              fontSize: { xs: '1.8rem', sm: '2rem', md: '2.25rem' },
            }}
          >
            Budget-Aware AutoML Orchestrator
          </Typography>
          <Typography variant="body1" sx={{ mb: { xs: 2.5, md: 3.5 }, color: 'rgba(255,255,255,0.86)', maxWidth: 700, fontSize: { xs: '0.98rem', md: '1.1rem' }, lineHeight: 1.75 }}>
            Upload a dataset, pick a target column, set a time budget, and let the system
            automatically preprocess, train, and find the best model — all within your compute budget.
          </Typography>
          <Box sx={{ display: 'flex', gap: 1.5, flexWrap: 'wrap' }}>
            <Button
              component={Link}
              to="/upload"
              variant="contained"
              size="large"
              endIcon={<ArrowRight size={20} />}
              sx={{
                minHeight: 48,
                background: '#fff',
                color: '#102A43',
                borderRadius: '8px',
                boxShadow: '0 2px 6px rgba(16,42,67,0.16)',
                px: { xs: 2.5, sm: 3.5 },
                '&:hover': { background: '#F0F7FF', boxShadow: '0 3px 8px rgba(16,42,67,0.2)' },
              }}
            >
              Start Training
            </Button>
            <Button
              component={Link}
              to="/history"
              variant="outlined"
              size="large"
              sx={{
                minHeight: 48,
                borderColor: 'rgba(255,255,255,0.48)',
                color: '#fff',
                borderRadius: '8px',
                px: { xs: 2.5, sm: 3.5 },
                background: 'rgba(255,255,255,0.08)',
                '&:hover': { borderColor: '#fff', background: 'rgba(255,255,255,0.16)' },
              }}
            >
              View History
            </Button>
          </Box>
        </Box>
      </Paper>

      <Box
        component="section"
        aria-labelledby="workflow-heading"
        sx={{
          mb: 5,
          p: { xs: 2, sm: 2.5, md: 3 },
          borderRadius: '12px',
          border: '1px solid #E2E8F0',
          backgroundColor: '#FFFFFF',
          boxShadow: '0 1px 3px rgba(16,42,67,0.06)',
        }}
      >
        <Box sx={{ mb: 2.5 }}>
          <Typography id="workflow-heading" variant="h5" sx={{ fontFamily: 'Inter', fontWeight: 700, mb: 0.25 }}>
            AutoML workflow
          </Typography>
          <Typography variant="body2" color="text.secondary" sx={{ lineHeight: 1.6 }}>
            Follow each step from a raw dataset to a tracked experiment.
          </Typography>
        </Box>
        <Box
          sx={{
            display: 'grid',
            gridTemplateColumns: {
              xs: 'minmax(0, 1fr)',
              sm: 'repeat(2, minmax(0, 1fr))',
              lg: 'repeat(5, minmax(0, 1fr))',
            },
            gap: { xs: 2, sm: 2.5, lg: 2 },
          }}
        >
          {workflow.map((step, index) => {
            const Icon = step.icon;
            const hasNextStep = index < workflow.length - 1;
            return (
              <Box key={step.number} sx={{ position: 'relative', minWidth: 0 }}>
                <Paper
                  component={Link}
                  to={step.path}
                  elevation={0}
                  sx={{
                    display: 'block',
                    height: '100%',
                    minHeight: 190,
                    p: 2.25,
                    color: 'inherit',
                    textDecoration: 'none',
                    borderRadius: '10px',
                    border: '1px solid #E2E8F0',
                    boxShadow: '0 1px 3px rgba(16,42,67,0.06)',
                    transition: 'transform 180ms ease, box-shadow 180ms ease, border-color 180ms ease',
                    '&:hover': {
                      transform: 'translateY(-3px)',
                      borderColor: step.tint,
                      boxShadow: '0 4px 12px rgba(16,42,67,0.1)',
                    },
                    '&:focus-visible': {
                      outline: `3px solid ${step.tint}`,
                      outlineOffset: 3,
                    },
                  }}
                >
                  <Box sx={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', mb: 1.75 }}>
                    <Typography
                      variant="overline"
                      sx={{ color: 'text.secondary', fontWeight: 700, letterSpacing: 1.1, lineHeight: 1 }}
                    >
                      STEP {step.number}
                    </Typography>
                    <Box
                      sx={{
                        width: 28,
                        height: 28,
                        display: 'grid',
                        placeItems: 'center',
                        borderRadius: '50%',
                        color: step.color,
                        bgcolor: step.tint,
                        fontSize: '0.72rem',
                        fontWeight: 700,
                        lineHeight: 1,
                      }}
                    >
                      {step.number}
                    </Box>
                  </Box>
                  <Box
                    sx={{
                      width: 42,
                      height: 42,
                      display: 'grid',
                      placeItems: 'center',
                      mb: 1.5,
                      borderRadius: '13px',
                      color: step.color,
                      backgroundColor: '#EAF3FC',
                    }}
                  >
                    <Icon size={21} strokeWidth={2.1} />
                  </Box>
                  <Typography variant="subtitle1" sx={{ fontWeight: 700, lineHeight: 1.35, mb: 0.5 }}>
                    {step.title}
                  </Typography>
                  <Typography variant="caption" color="text.secondary" sx={{ display: 'block', lineHeight: 1.55 }}>
                    {step.description}
                  </Typography>
                </Paper>
                {hasNextStep && (
                  <>
                    <Box
                      aria-hidden="true"
                      sx={{
                        display: { xs: 'none', lg: 'grid' },
                        placeItems: 'center',
                        position: 'absolute',
                        zIndex: 1,
                        top: '50%',
                        right: -18,
                        color: 'rgba(23,105,170,0.55)',
                        transform: 'translateY(-50%)',
                        pointerEvents: 'none',
                      }}
                    >
                      <ArrowRight size={17} />
                    </Box>
                    <Box
                      aria-hidden="true"
                      sx={{
                        display: { xs: 'grid', sm: 'none' },
                        placeItems: 'center',
                        position: 'absolute',
                        zIndex: 1,
                        bottom: -19,
                        left: '50%',
                        color: 'rgba(23,105,170,0.55)',
                        transform: 'translateX(-50%)',
                        pointerEvents: 'none',
                      }}
                    >
                      <ArrowDown size={16} />
                    </Box>
                  </>
                )}
              </Box>
            );
          })}
        </Box>
      </Box>

      {/* Feature cards */}
      <Grid container spacing={{ xs: 2, md: 3 }} sx={{ mb: 5 }}>
        {features.map((f) => {
          const Icon = f.icon;
          return (
            <Grid size={{ xs: 12, sm: 6, md: 4 }} key={f.title}>
              <Paper
                elevation={0}
                sx={{
                  p: 3,
                  borderRadius: '12px',
                  border: '1px solid #E2E8F0',
                  boxShadow: '0 1px 3px rgba(16,42,67,0.06)',
                  height: '100%',
                  transition: 'transform 0.25s ease, box-shadow 0.25s ease',
                  '&:hover': { transform: 'translateY(-2px)', boxShadow: '0 4px 12px rgba(16,42,67,0.1)' },
                }}
              >
                <Box
                  sx={{
                    width: 52, height: 52, borderRadius: '14px',
                    background: f.gradient,
                    display: 'flex', alignItems: 'center', justifyContent: 'center',
                    mb: 2,
                  }}
                >
                  <Icon size={26} color="#fff" />
                </Box>
                <Typography variant="h6" sx={{ fontFamily: 'Inter', fontWeight: 600, mb: 0.5 }}>
                  {f.title}
                </Typography>
                <Typography variant="body2" color="text.secondary">
                  {f.desc}
                </Typography>
              </Paper>
            </Grid>
          );
        })}
      </Grid>

    </Container>
  );
}

export default Dashboard;
