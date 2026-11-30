import { useCallback, useMemo, useRef, useState } from 'react';
import { Link, useNavigate } from 'react-router-dom';
import {
  Box, Typography, Container, Paper, Button, MenuItem, Select, InputLabel, FormControl,
  Alert, Stepper, Step, StepLabel, CircularProgress, Accordion, AccordionSummary, AccordionDetails,
  Chip,
} from '@mui/material';
import { Wand2, ArrowRight, CheckCircle2, ChevronDown, UploadCloud, SlidersHorizontal, Play, Target, TrendingUp } from 'lucide-react';
import UploadCard from '../components/UploadCard';
import DatasetPreview from '../components/DatasetPreview';
import PreprocessSummary from '../components/PreprocessSummary';
import TrainingCard from '../components/TrainingCard';
import { preprocessDataset, trainDataset } from '../services/api';

const steps = ['Upload Dataset', 'Select Target', 'Preprocess', 'Train'];
const classificationTargets = ['target', 'label', 'class', 'species', 'outcome', 'diagnosis'];
const regressionTargets = ['median_house_value', 'price', 'salary', 'income', 'house_value', 'sale_price'];

function detectTask(targetColumn, taskTypes = {}) {
  if (!targetColumn) return '';
  return taskTypes[targetColumn] || '';
}

function chooseTarget(columns) {
  const normalizedColumns = new Map(columns.map((column) => [column.trim().toLowerCase(), column]));
  const preferredTargets = [...classificationTargets, ...regressionTargets];
  return preferredTargets.reduce((selected, target) => selected || normalizedColumns.get(target), '');
}

function Upload() {
  const navigate = useNavigate();
  const [activeStep, setActiveStep] = useState(0);
  const [uploadData, setUploadData] = useState(null);
  const [filename, setFilename] = useState('');
  const [targetColumn, setTargetColumn] = useState('');
  const [detectedTask, setDetectedTask] = useState('');
  const [preprocessing, setPreprocessing] = useState(false);
  const [preprocessResult, setPreprocessResult] = useState(null);
  const [preprocessError, setPreprocessError] = useState('');
  const [timeBudget, setTimeBudget] = useState(30);
  const [training, setTraining] = useState(false);
  const [trainError, setTrainError] = useState('');
  const [trainResults, setTrainResults] = useState(null);
  const requestLocks = useRef({ preprocess: false, train: false });
  const stepRefs = useRef({ 1: null, 2: null, 3: null });

  const scrollToStep = useCallback((step) => {
    window.requestAnimationFrame(() => {
      stepRefs.current[step]?.scrollIntoView({ behavior: 'smooth', block: 'start' });
    });
  }, []);

  const handleUploaded = useCallback((data, name) => {
    const nextTarget = chooseTarget(data.columns || []);
    setUploadData(data);
    setFilename(data.filename || name);
    setTargetColumn(nextTarget);
    setDetectedTask(detectTask(nextTarget, data.task_types));
    setActiveStep(1);
    setPreprocessResult(null);
    setTrainResults(null);
    sessionStorage.removeItem('trainResults');
    sessionStorage.removeItem('trainContext');
    scrollToStep(1);
  }, [scrollToStep]);

  const handlePreprocess = useCallback(async () => {
    if (!filename || !targetColumn || requestLocks.current.preprocess) return;
    requestLocks.current.preprocess = true;
    setPreprocessing(true);
    setActiveStep(2);
    setPreprocessError('');
    try {
      const result = await preprocessDataset({ filename, target_column: targetColumn });
      setPreprocessResult(result);
      setDetectedTask(result.task_type || detectTask(targetColumn, uploadData?.task_types));
      setActiveStep(3);
      scrollToStep(3);
    } catch (err) {
      setPreprocessError(err.message || 'Preprocessing failed. Is the backend running?');
      setActiveStep(1);
    } finally {
      requestLocks.current.preprocess = false;
      setPreprocessing(false);
    }
  }, [filename, scrollToStep, targetColumn, uploadData]);

  const handleTrain = useCallback(async () => {
    if (requestLocks.current.train) return;
    requestLocks.current.train = true;
    const processedFile = preprocessResult?.processed_file || filename;
    setTraining(true);
    setTrainError('');
    setTrainResults(null);
    sessionStorage.removeItem('trainResults');
    sessionStorage.removeItem('trainContext');
    try {
      const result = await trainDataset({
        filename: processedFile,
        target_column: targetColumn,
        time_budget: timeBudget,
      });
      setTrainResults(result);
      sessionStorage.setItem('trainResults', JSON.stringify(result));
      sessionStorage.setItem('trainContext', JSON.stringify({
        dataset: processedFile.replace(/\.csv$/i, ''),
        target_column: targetColumn,
        time_budget: timeBudget,
      }));
      window.dispatchEvent(new Event('trainComplete'));
      window.setTimeout(() => navigate('/results'), 320);
    } catch (err) {
      const message = err.message || 'Training failed. Is the backend running?';
      setTrainError(
        message.includes('y_pred')
          ? `AutoML did not return predictions to evaluate. The search budget may be too short; increase it and retry. Details: ${message}`
          : message,
      );
    } finally {
      requestLocks.current.train = false;
      setTraining(false);
    }
  }, [filename, navigate, preprocessResult, targetColumn, timeBudget]);

  const columns = useMemo(() => uploadData?.columns || [], [uploadData]);
  const preview = useMemo(() => ({
    filename,
    rows: uploadData?.rows ?? uploadData?.num_rows ?? 0,
    columns,
    sample: (uploadData?.preview || uploadData?.sample || []).slice(0, 5),
  }), [columns, filename, uploadData]);

  const handleTargetChange = useCallback((event) => {
    const nextTarget = event.target.value ?? '';
    setTargetColumn(nextTarget);
    setDetectedTask(detectTask(nextTarget, uploadData?.task_types));
    setPreprocessResult(null);
    setPreprocessError('');
    setTrainResults(null);
    setTrainError('');
    setActiveStep(1);
    sessionStorage.removeItem('trainResults');
    sessionStorage.removeItem('trainContext');
  }, [uploadData]);

  const wizardCardSx = {
    mb: 1.5,
    borderRadius: '12px !important',
    border: '1px solid #E2E8F0',
    boxShadow: '0 1px 3px rgba(16,42,67,0.06)',
    backgroundColor: '#FFFFFF',
    overflow: 'hidden',
    '&:before': { display: 'none' },
    '&.Mui-expanded': { margin: '0 0 12px' },
  };

  const summarySx = {
    minHeight: 68,
    px: { xs: 2, sm: 2.5 },
    '&.Mui-expanded': { minHeight: 68 },
    '& .MuiAccordionSummary-content': { my: 1.5, minWidth: 0 },
  };

  return (
    <Container maxWidth="md" sx={{ py: { xs: 2.5, sm: 4 } }}>
      <Typography variant="h4" sx={{ fontFamily: 'Inter', fontWeight: 700, mb: 0.75 }}>
        Upload & Train
      </Typography>
      <Typography variant="body1" color="text.secondary" sx={{ mb: { xs: 2.5, sm: 3 } }}>
        Upload a dataset, prepare it for learning, then review your model and tracked experiment.
      </Typography>

      <Stepper activeStep={activeStep} alternativeLabel sx={{ mb: { xs: 2.5, sm: 3.5 }, '& .MuiStepIcon-root': { color: 'primary.main' } }}>
        {steps.map((label) => (
          <Step key={label}>
            <StepLabel sx={{ '& .MuiStepLabel-label': { fontFamily: 'Inter', fontWeight: 600 } }}>
              {label}
            </StepLabel>
          </Step>
        ))}
      </Stepper>

      <Box ref={(node) => { stepRefs.current[0] = node; }}>
      <Accordion expanded={activeStep === 0} sx={wizardCardSx}>
        <AccordionSummary expandIcon={<ChevronDown size={20} />} sx={summarySx}>
          <Box sx={{ display: 'flex', alignItems: 'center', gap: 1.5, minWidth: 0 }}>
            <UploadCloud size={22} color="#1769AA" />
            <Box sx={{ minWidth: 0 }}>
              <Typography sx={{ fontFamily: 'Inter', fontWeight: 700 }}>1. Upload Dataset</Typography>
              <Typography variant="body2" color="text.secondary" noWrap>
                {uploadData ? `${filename} uploaded` : 'Choose a CSV file to begin'}
              </Typography>
            </Box>
            {uploadData && <CheckCircle2 size={19} color="#16A34A" />}
          </Box>
        </AccordionSummary>
        <AccordionDetails sx={{ px: { xs: 2, sm: 2.5 }, pb: 2.5 }}>
          <UploadCard onUploaded={handleUploaded} disabled={activeStep !== 0} />
        </AccordionDetails>
      </Accordion>
      </Box>

      {uploadData && (
        <Paper elevation={0} sx={{ p: { xs: 1.5, sm: 2 }, mb: 1.5, borderRadius: '12px', border: '1px solid #E2E8F0', boxShadow: '0 1px 3px rgba(16,42,67,0.06)', backgroundColor: '#FFFFFF', '& .MuiTypography-h6': { fontSize: '1rem', mb: 1 } }}>
          <DatasetPreview preview={preview} />
        </Paper>
      )}

      <Box ref={(node) => { stepRefs.current[1] = node; }}>
      <Accordion expanded={activeStep === 1 || activeStep === 2} sx={wizardCardSx}>
        <AccordionSummary expandIcon={<ChevronDown size={20} />} sx={summarySx}>
          <Box sx={{ display: 'flex', alignItems: 'center', gap: 1.5, minWidth: 0 }}>
            <SlidersHorizontal size={22} color="#3182CE" />
            <Box sx={{ minWidth: 0 }}>
              <Typography sx={{ fontFamily: 'Inter', fontWeight: 700 }}>2. Select Target & Preprocess</Typography>
              <Typography variant="body2" color="text.secondary" noWrap>
                {preprocessResult ? 'Dataset is ready for training' : 'Choose the prediction target'}
              </Typography>
            </Box>
            {preprocessResult && <CheckCircle2 size={19} color="#16A34A" />}
          </Box>
        </AccordionSummary>
        <AccordionDetails sx={{ px: { xs: 2, sm: 2.5 }, pb: 2.5 }}>
          <FormControl fullWidth>
            <InputLabel>Target Column</InputLabel>
            <Select
              value={targetColumn ?? ''}
              label="Target Column"
              onChange={handleTargetChange}
              disabled={preprocessing || training}
            >
              {columns.map((col) => <MenuItem key={col} value={col}>{col}</MenuItem>)}
            </Select>
          </FormControl>
          {detectedTask && (
            <Chip
              key={detectedTask}
              icon={detectedTask === 'regression' ? <TrendingUp size={17} /> : <Target size={17} />}
              label={`${detectedTask === 'regression' ? 'Regression' : 'Classification'} detected`}
              sx={{
                mt: 1.5,
                color: detectedTask === 'regression' ? '#16A34A' : '#1769AA',
                backgroundColor: detectedTask === 'regression' ? 'rgba(22,163,74,0.14)' : 'rgba(23,105,170,0.14)',
                border: detectedTask === 'regression' ? '1px solid rgba(22,163,74,0.24)' : '1px solid rgba(23,105,170,0.2)',
                animation: 'targetBadgeFade 220ms ease-out',
                '@keyframes targetBadgeFade': {
                  from: { opacity: 0, transform: 'translateY(-4px)' },
                  to: { opacity: 1, transform: 'translateY(0)' },
                },
              }}
            />
          )}
          <Button variant="contained" onClick={handlePreprocess} disabled={!targetColumn || preprocessing || training} startIcon={preprocessing ? <CircularProgress size={18} color="inherit" /> : <Wand2 size={18} />} sx={{ mt: 2, minHeight: 48, pointerEvents: preprocessing || training ? 'none' : 'auto', backgroundColor: '#1769AA' }}>
            {preprocessing ? 'Preprocessing dataset...' : 'Preprocess Dataset'}
          </Button>
          {preprocessError && <Alert severity="error" sx={{ mt: 2, borderRadius: 3 }}>{preprocessError}</Alert>}
        </AccordionDetails>
      </Accordion>
      </Box>

      {preprocessResult && (
        <Box sx={{ mb: 1.5 }}>
          <Alert severity="success" sx={{ mb: 2, borderRadius: 3 }}>
            Preprocessing complete. The processed dataset is ready for training.
          </Alert>
          <PreprocessSummary summary={preprocessResult} />
        </Box>
      )}

      <Box ref={(node) => { stepRefs.current[3] = node; }}>
      <Accordion expanded={activeStep === 3} sx={wizardCardSx}>
        <AccordionSummary expandIcon={<ChevronDown size={20} />} sx={summarySx}>
          <Box sx={{ display: 'flex', alignItems: 'center', gap: 1.5, minWidth: 0 }}>
            <Play size={22} color="#16A34A" />
            <Box sx={{ minWidth: 0 }}>
              <Typography sx={{ fontFamily: 'Inter', fontWeight: 700 }}>3. Train Model</Typography>
              <Typography variant="body2" color="text.secondary" noWrap>
                {trainResults ? 'Training complete' : 'Set a time budget and train'}
              </Typography>
            </Box>
            {trainResults && <CheckCircle2 size={19} color="#16A34A" />}
          </Box>
        </AccordionSummary>
        <AccordionDetails sx={{ px: { xs: 2, sm: 2.5 }, pb: 2.5 }}>
          <TrainingCard timeBudget={timeBudget} setTimeBudget={setTimeBudget} onTrain={handleTrain} training={training} disabled={!preprocessResult} error={trainError} />
          {trainResults && (
            <Paper elevation={0} sx={{ mt: 2, p: 2.5, borderRadius: '12px', backgroundColor: '#F0F7FF', border: '1px solid #E2E8F0', boxShadow: '0 1px 3px rgba(16,42,67,0.06)', animation: 'trainingSuccessFade 320ms ease-out', '@keyframes trainingSuccessFade': { from: { opacity: 0, transform: 'translateY(8px)' }, to: { opacity: 1, transform: 'translateY(0)' } } }}>
              <Box sx={{ display: 'flex', alignItems: 'center', gap: 1, mb: 1 }}>
                <CheckCircle2 size={22} color="#16A34A" />
                <Typography variant="h6" sx={{ fontFamily: 'Inter' }}>Training Complete!</Typography>
              </Box>
              <Typography variant="body2" color="text.secondary" sx={{ mb: 2 }}>Best model: <strong>{trainResults.best_model_name ?? trainResults.best_model ?? '—'}</strong></Typography>
              <Button component={Link} to="/results" variant="contained" endIcon={<ArrowRight size={18} />} sx={{ backgroundColor: '#1769AA' }}>View Results</Button>
            </Paper>
          )}
        </AccordionDetails>
      </Accordion>
      </Box>
    </Container>
  );
}

export default Upload;
