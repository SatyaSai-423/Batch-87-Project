import { memo } from 'react';
import { Alert, AlertTitle, Box, Typography, Grid, Paper, Chip } from '@mui/material';
import { FileText, FileCheck2, CopyX, Hash, Type, FileSpreadsheet } from 'lucide-react';

function StatCard({ icon: Icon, label, value, gradient }) {
  return (
    <Paper
      elevation={0}
      sx={{
        width: '100%',
        height: '100%',
        p: 2.5,
        display: 'flex',
        flexDirection: 'column',
        minWidth: 0,
        borderRadius: '12px',
        border: '1px solid #E2E8F0',
        boxShadow: '0 1px 3px rgba(16,42,67,0.06)',
        backgroundColor: '#FFFFFF',
        transition: 'transform 0.2s ease, box-shadow 0.2s ease',
        '&:hover': {
          transform: 'translateY(-2px)',
          boxShadow: '0 3px 8px rgba(16,42,67,0.1)',
        },
      }}
    >
      <Box
        sx={{
          width: 44,
          height: 44,
          borderRadius: '12px',
          backgroundColor: gradient,
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'center',
          mb: 1.5,
        }}
      >
        <Icon size={22} color="#fff" />
      </Box>
      <Typography variant="caption" color="text.secondary" sx={{ fontWeight: 600, letterSpacing: 0.5, textTransform: 'uppercase', display: 'block' }}>
        {label}
      </Typography>
      <Box sx={{ mt: 0.75, minWidth: 0, flex: 1 }}>
        {value}
      </Box>
    </Paper>
  );
}

function ColumnChips({ columns, tone }) {
  const values = Array.isArray(columns) ? columns : [];

  if (!values.length) {
    return <Typography color="text.disabled">—</Typography>;
  }

  return (
    <Box
      sx={{
        maxHeight: 88,
        overflowY: 'auto',
        overflowX: 'hidden',
        pr: 0.5,
        display: 'flex',
        flexWrap: 'wrap',
        alignContent: 'flex-start',
        gap: 0.75,
      }}
    >
      {values.map((column) => (
        <Chip
          key={column}
          label={column}
          size="small"
          sx={{
            maxWidth: '100%',
            color: tone.color,
            backgroundColor: tone.background,
            border: '1px solid rgba(16,42,67,0.05)',
            '& .MuiChip-label': {
              display: 'block',
              maxWidth: '100%',
              overflow: 'hidden',
              textOverflow: 'ellipsis',
              whiteSpace: 'nowrap',
            },
          }}
        />
      ))}
    </Box>
  );
}

function ValueText({ children }) {
  return (
    <Typography
      variant="h5"
      sx={{
        fontFamily: 'Inter',
        fontWeight: 700,
        overflow: 'hidden',
        textOverflow: 'ellipsis',
        whiteSpace: 'nowrap',
      }}
    >
      {children}
    </Typography>
  );
}

function PreprocessSummary({ summary }) {
  if (!summary) return null;

  return (
    <Box>
      <Typography variant="h6" sx={{ fontFamily: 'Inter', mb: 2 }}>
        Preprocessing Summary
      </Typography>
      <Grid container spacing={2}>
        <Grid size={{ xs: 12, sm: 6, md: 4 }} sx={{ display: 'flex' }}>
          <StatCard icon={FileText} label="Original Rows" value={<ValueText>{summary.original_rows ?? '—'}</ValueText>} gradient="#1769AA" />
        </Grid>
        <Grid size={{ xs: 12, sm: 6, md: 4 }} sx={{ display: 'flex' }}>
          <StatCard icon={FileCheck2} label="Rows After Staging" value={<ValueText>{summary.final_rows ?? '—'}</ValueText>} gradient="#16A34A" />
        </Grid>
        <Grid size={{ xs: 12, sm: 6, md: 4 }} sx={{ display: 'flex' }}>
          <StatCard icon={CopyX} label="Rows Removed During Staging" value={<ValueText>{summary.removed_duplicates ?? '—'}</ValueText>} gradient="#F59E0B" />
        </Grid>
        <Grid size={{ xs: 12, sm: 6, md: 4 }} sx={{ display: 'flex' }}>
          <StatCard icon={Hash} label="Numeric Columns" value={<ColumnChips columns={summary.numeric_columns} tone={{ color: '#1769AA', background: 'rgba(49,130,206,0.12)', border: 'rgba(49,130,206,0.24)' }} />} gradient="#3182CE" />
        </Grid>
        <Grid size={{ xs: 12, sm: 6, md: 4 }} sx={{ display: 'flex' }}>
          <StatCard icon={Type} label="Categorical Columns" value={<ColumnChips columns={summary.categorical_columns} tone={{ color: '#102A43', background: 'rgba(49,130,206,0.12)', border: 'rgba(49,130,206,0.24)' }} />} gradient="#3182CE" />
        </Grid>
        <Grid size={{ xs: 12, sm: 6, md: 4 }} sx={{ display: 'flex' }}>
          <StatCard
            icon={FileSpreadsheet}
            label="Processed File"
            value={(summary.processed_file ?? summary.processed_filename) ? (
              <Chip
                label={summary.processed_file ?? summary.processed_filename}
                size="small"
                sx={{
                  maxWidth: '100%',
                  color: '#1769AA',
                  backgroundColor: '#EAF3FC',
                  border: '1px solid #D6E8F7',
                  '& .MuiChip-label': {
                    display: 'block',
                    maxWidth: '100%',
                    overflow: 'hidden',
                    textOverflow: 'ellipsis',
                    whiteSpace: 'nowrap',
                  },
                }}
              />
            ) : <Typography color="text.disabled">—</Typography>}
            gradient="#1769AA"
          />
        </Grid>
      </Grid>
      <Alert severity="info" sx={{ mt: 2, borderRadius: 3 }}>
        <AlertTitle>Missing values</AlertTitle>
        Missing values may still be present after staging. Imputation happens during
        training: it is fit on the training split only, then the same fitted
        preprocessing is applied to validation and test data.
      </Alert>
      {(summary.processed_file ?? summary.processed_filename) && (
        <Typography variant="body2" color="text.secondary" sx={{ mt: 1.5 }}>
          Processed file: <strong>{summary.processed_file ?? summary.processed_filename}</strong>
        </Typography>
      )}
    </Box>
  );
}

export default memo(PreprocessSummary);
