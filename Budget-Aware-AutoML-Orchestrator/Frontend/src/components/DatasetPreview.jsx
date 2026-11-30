import { memo, useMemo } from 'react';
import { Box, Typography, Paper, Table, TableBody, TableCell, TableContainer, TableHead, TableRow, Chip } from '@mui/material';
import { Table2, Columns3 } from 'lucide-react';

function DatasetPreview({ preview }) {
  const { filename, rows, columns = [], sample = [] } = preview || {};
  const visibleColumns = useMemo(() => columns || [], [columns]);
  const visibleRows = useMemo(() => (sample || []).slice(0, 5), [sample]);

  if (!preview) return null;

  return (
    <Box sx={{ width: '100%', minWidth: 0 }}>
      <Box sx={{ display: 'flex', alignItems: 'center', gap: 1, mb: 2 }}>
        <Table2 size={20} color="#1769AA" />
        <Typography variant="h6" sx={{ fontFamily: 'Inter' }}>
          Dataset Preview
        </Typography>
      </Box>

      <Box sx={{ display: 'flex', gap: 1, mb: 2, flexWrap: 'wrap' }}>
        <Chip label={filename} color="primary" variant="outlined" />
        <Chip label={`${rows} rows`} sx={{ bgcolor: 'rgba(22,163,74,0.1)', color: '#16A34A', fontWeight: 600 }} />
        <Chip label={`${visibleColumns.length} columns`} sx={{ bgcolor: 'rgba(49,130,206,0.1)', color: '#1769AA', fontWeight: 600 }} />
      </Box>

      <TableContainer
        component={Paper}
        sx={{
          width: '100%',
          borderRadius: '12px',
          overflowX: 'auto',
          overflowY: 'auto',
          border: '1px solid #E2E8F0',
          boxShadow: '0 1px 3px rgba(16,42,67,0.06)',
          maxHeight: 390,
          backgroundColor: '#FFFFFF',
        }}
      >
        <Table
          stickyHeader
          sx={{
            minWidth: 900,
            tableLayout: 'auto',
          }}
        >
          <TableHead>
            <TableRow>
              {visibleColumns.map((col) => (
                <TableCell
                  key={col}
                  sx={{
                    height: 52,
                    minWidth: 150,
                    px: 2,
                    py: 1,
                    fontSize: '15px',
                    lineHeight: 1.35,
                    fontWeight: 700,
                    bgcolor: '#F1F5F9',
                    color: 'primary.main',
                    fontFamily: 'Inter',
                    whiteSpace: 'normal',
                    overflowWrap: 'anywhere',
                  }}
                >
                  <Box sx={{ display: 'flex', alignItems: 'flex-start', gap: 0.5 }}>
                    <Columns3 size={14} />
                    {col}
                  </Box>
                </TableCell>
              ))}
            </TableRow>
          </TableHead>
          <TableBody>
            {visibleRows.map((row, i) => (
              <TableRow
                key={i}
                sx={{
                  bgcolor: i % 2 === 0 ? '#FFFFFF' : 'transparent',
                  '&:hover': { bgcolor: 'rgba(23,105,170,0.04)' },
                }}
              >
                {visibleColumns.map((col) => (
                  <TableCell
                    key={col}
                    sx={{
                      height: 52,
                      minWidth: 150,
                      px: 2,
                      py: 1,
                      color: 'text.secondary',
                      fontFamily: 'Inter',
                      fontSize: '14px',
                      lineHeight: 1.45,
                      whiteSpace: 'normal',
                      overflowWrap: 'anywhere',
                      verticalAlign: 'middle',
                    }}
                  >
                    {String(row[col] ?? '')}
                  </TableCell>
                ))}
              </TableRow>
            ))}
          </TableBody>
        </Table>
      </TableContainer>
    </Box>
  );
}

export default memo(DatasetPreview);
