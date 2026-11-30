import { memo, useCallback, useRef, useState } from 'react';
import {
  Box,
  Typography,
  Paper,
  Button,
  LinearProgress,
  Alert,
  CircularProgress,
} from '@mui/material';
import { UploadCloud, CheckCircle2 } from 'lucide-react';
import { uploadDataset } from '../services/api';

function UploadCard({ onUploaded, disabled }) {
  const [dragging, setDragging] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [progress, setProgress] = useState(0);
  const [error, setError] = useState('');
  const [filename, setFilename] = useState('');
  const inputRef = useRef(null);
  const uploadLock = useRef(false);

  const handleFile = useCallback(async (file) => {
    if (!file || disabled || uploadLock.current) return;
    if (!file.name.toLowerCase().endsWith('.csv')) {
      setError('Please upload a CSV file.');
      return;
    }
    setError('');
    uploadLock.current = true;
    setUploading(true);
    setProgress(0);
    setFilename(file.name);
    try {
      const data = await uploadDataset(file, setProgress);
      setUploading(false);
      onUploaded(data, file.name);
    } catch (err) {
      setError(err.message || 'Upload failed. Is the backend running on port 8000?');
      setUploading(false);
      setProgress(0);
      setFilename('');
    } finally {
      uploadLock.current = false;
    }
  }, [disabled, onUploaded]);

  const onDrop = useCallback((e) => {
    e.preventDefault();
    setDragging(false);
    if (disabled) return;
    const file = e.dataTransfer.files[0];
    handleFile(file);
  }, [disabled, handleFile]);

  return (
    <Box>
      <Paper
        onDragOver={(e) => { e.preventDefault(); if (!disabled) setDragging(true); }}
        onDragLeave={() => setDragging(false)}
        onDrop={onDrop}
        onClick={() => !disabled && !uploading && inputRef.current?.click()}
        sx={{
          p: 5,
          textAlign: 'center',
          cursor: disabled || uploading ? 'default' : 'pointer',
          opacity: disabled ? 0.5 : 1,
          border: '2px dashed',
          borderColor: dragging ? 'secondary.main' : 'rgba(23,105,170,0.3)',
          borderRadius: 2,
          backgroundColor: dragging ? '#F0F7FF' : '#FFFFFF',
          transition: 'all 0.3s ease',
          pointerEvents: uploading || disabled ? 'none' : 'auto',
          '&:hover': {
            borderColor: disabled ? 'rgba(23,105,170,0.3)' : 'primary.main',
            boxShadow: disabled ? 'none' : '0 3px 10px rgba(16,42,67,0.08)',
          },
        }}
      >
        <input
          ref={inputRef}
          type="file"
          accept=".csv"
          hidden
          onChange={(e) => {
            handleFile(e.target.files[0]);
            e.target.value = '';
          }}
        />
        <Box
          sx={{
            width: 72,
            height: 72,
            mx: 'auto',
            mb: 2,
            borderRadius: '50%',
            backgroundColor: '#1769AA',
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'center',
            boxShadow: '0 2px 6px rgba(16,42,67,0.16)',
          }}
        >
          {uploading ? (
            <CircularProgress size={32} sx={{ color: '#fff' }} />
          ) : filename ? (
            <CheckCircle2 size={32} color="#fff" />
          ) : (
            <UploadCloud size={32} color="#fff" />
          )}
        </Box>

        <Typography variant="h6" sx={{ fontFamily: 'Inter', mb: 0.5 }}>
          {uploading ? 'Uploading dataset...' : filename ? filename : 'Drag & drop your CSV here'}
        </Typography>
        <Typography variant="body2" color="text.secondary">
          {uploading
            ? progress > 0 ? `Uploading ${progress}%` : 'Uploading file…'
            : filename ? 'Upload complete — dataset is ready to configure' : 'or click to browse — CSV files only'}
        </Typography>

        {uploading && (
          <Box sx={{ mt: 3, maxWidth: 400, mx: 'auto' }}>
            <LinearProgress
              variant={progress > 0 ? 'determinate' : 'indeterminate'}
              value={progress > 0 ? progress : undefined}
              sx={{
                height: 8,
                borderRadius: 999,
                bgcolor: 'rgba(23,105,170,0.1)',
                '& .MuiLinearProgress-bar': {
                  borderRadius: 999,
                  backgroundColor: '#1769AA',
                },
              }}
            />
          </Box>
        )}

        {!disabled && (
          <Button
            variant="contained"
            disabled={uploading}
            startIcon={uploading ? <CircularProgress size={18} color="inherit" /> : <UploadCloud size={18} />}
            sx={{
              mt: 3,
              minHeight: 48,
              pointerEvents: 'none',
              backgroundColor: '#1769AA',
              boxShadow: '0 2px 6px rgba(16,42,67,0.16)',
            }}
          >
            {uploading ? 'Uploading dataset...' : 'Choose File'}
          </Button>
        )}
      </Paper>

      {error && (
        <Alert severity="error" sx={{ mt: 2, borderRadius: 3 }}>
          {error}
        </Alert>
      )}
    </Box>
  );
}

export default memo(UploadCard);
