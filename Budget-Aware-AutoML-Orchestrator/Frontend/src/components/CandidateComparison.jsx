import {
  Box,
  Chip,
  Paper,
  Table,
  TableBody,
  TableCell,
  TableContainer,
  TableHead,
  TableRow,
  Tooltip,
  Typography,
} from '@mui/material';
import { AlertCircle, Check, CircleHelp } from 'lucide-react';
import {
  firstAvailableValue,
  formatDisplayValue,
  formatMetricScore,
  formatQuantity,
  formatSeconds,
} from '../utils/resultsDisplay';

function SummaryItem({ label, value }) {
  return (
    <Box>
      <Typography variant="caption" color="text.secondary" sx={{ display: 'block', fontWeight: 600 }}>
        {label}
      </Typography>
      <Typography variant="subtitle2" sx={{ fontWeight: 700 }}>
        {value}
      </Typography>
    </Box>
  );
}

function ParetoStatus({ eligible, frontier }) {
  if (frontier === true) {
    return <Chip size="small" color="primary" label="Frontier" />;
  }
  if (eligible === true) {
    return <Chip size="small" variant="outlined" color="primary" label="Eligible" />;
  }
  if (eligible === false || frontier === false) {
    return <Chip size="small" variant="outlined" label="Not eligible" />;
  }
  return <Typography variant="body2" color="text.secondary">Not available</Typography>;
}

function CandidateStatus({ candidate }) {
  const reason = firstAvailableValue(candidate.failure_reason, candidate.pareto_exclusion_reason);
  const status = formatParetoExclusionReason(candidate.status);
  const promotion = candidate.promotion_status;
  const promotionLabel = promotion
    ? formatParetoExclusionReason(promotion)
    : 'Not promoted';
  const hasStopReason = candidate.promoted === false
    && typeof promotion === 'string'
    && promotion.startsWith('stopped_below_');

  return (
    <Box sx={{ display: 'flex', flexDirection: 'column', alignItems: 'flex-start', gap: 0.5, minWidth: 0 }}>
      <Box sx={{ display: 'flex', alignItems: 'center', flexWrap: 'wrap', gap: 0.5, minWidth: 0 }}>
        <Chip
          size="small"
          label={status}
          color={status.toLowerCase() === 'failed' ? 'error' : status.toLowerCase() === 'completed' ? 'success' : 'default'}
          variant="outlined"
        />
        {candidate.pruned === true && status.toLowerCase() !== 'pruned' && (
          <Chip size="small" label="Pruned" variant="outlined" />
        )}
        {candidate.promoted === true && <Chip size="small" label="Promoted" variant="outlined" color="success" />}
        {candidate.promoted === false
          && !hasStopReason
          && !(candidate.pruned === true && promotionLabel.toLowerCase() === 'pruned') && (
          <Chip
            size="small"
            label={promotionLabel}
            variant="outlined"
          />
        )}
        {reason && (
          <Tooltip title={formatParetoExclusionReason(reason)} arrow>
            <Box component="span" sx={{ display: 'inline-flex', color: 'text.secondary', cursor: 'help' }}>
              <AlertCircle size={16} aria-label="Candidate reason" />
            </Box>
          </Tooltip>
        )}
      </Box>
      {hasStopReason && (
        <Typography
          variant="caption"
          color="text.secondary"
          sx={{ maxWidth: '100%', whiteSpace: 'normal', overflowWrap: 'anywhere', lineHeight: 1.4 }}
        >
          {promotionLabel}
        </Typography>
      )}
    </Box>
  );
}

function formatParetoExclusionReason(reason) {
  if (typeof reason !== 'string') return formatDisplayValue(reason);

  const knownReasons = {
    trial_failed: 'Trial failed',
    trial_pruned: 'Pruned',
    trial_budget_limited: 'Trial limited by available budget',
    trial_out_of_budget: 'Trial exceeded the available budget',
    trial_incomplete: 'Trial did not complete',
    stopped_after_deadline: 'Stopped — deadline reached',
    stopped_below_low_median: 'Stopped — below low-fidelity median',
    stopped_below_medium_median: 'Stopped — below medium-fidelity median',
    budget_limited_before_low: 'Stopped — budget limit before low fidelity',
    budget_limited_before_medium: 'Stopped — budget limit before medium fidelity',
    budget_limited_before_high: 'Stopped — budget limit before high fidelity',
    completed_at_high: 'Completed at high fidelity',
    promoted_to_medium: 'Promoted to medium fidelity',
    promoted_to_high: 'Promoted to high fidelity',
    no_fidelity_stage_records: 'No fidelity-stage results available',
    flaml_aggregate_not_candidate_level: 'Aggregate FLAML result is not a candidate-level result',
    high_fidelity_stage_not_completed: 'High-fidelity stage did not complete',
    stage_not_completed_within_budget: 'Stage did not complete within budget',
    validation_score_out_of_range: 'Validation score is outside the expected range',
    high_fidelity_resource_not_full: 'High-fidelity resource allocation was incomplete',
  };
  if (knownReasons[reason]) return knownReasons[reason];

  const fidelityMatch = reason.match(/^not_primary_fidelity:(low|medium|high)$/);
  if (fidelityMatch) {
    const fidelity = fidelityMatch[1];
    return `${fidelity[0].toUpperCase()}${fidelity.slice(1)} fidelity — not primary fidelity`;
  }

  return reason.includes(' ')
    ? reason
    : reason.replace(/[_:]+/g, ' ').replace(/^\w/, (letter) => letter.toUpperCase());
}

function formatResourceAllocation(resource) {
  if (!resource || typeof resource !== 'object' || Array.isArray(resource)) {
    return formatDisplayValue(resource);
  }

  const parameter = firstAvailableValue(resource.parameter);
  const allocated = firstAvailableValue(resource.allocated);
  const maximum = firstAvailableValue(resource.maximum);
  if (parameter === undefined || allocated === undefined || maximum === undefined) {
    return formatDisplayValue(undefined);
  }

  return `${formatDisplayValue(allocated)} / ${formatDisplayValue(maximum)} ${formatDisplayValue(parameter)}`;
}

function CandidateComparison({
  candidates,
  candidateOrdering,
  taskType,
  metric,
  paretoSummary,
}) {
  if (!Array.isArray(candidates) || candidates.length === 0) {
    return (
      <Paper
        elevation={0}
        sx={{
          mt: 3,
          p: { xs: 2.5, sm: 3 },
          borderRadius: 2,
          border: '1px solid #E2E8F0',
          backgroundColor: '#FFFFFF',
        }}
      >
        <Typography variant="h5" sx={{ fontFamily: 'Inter', fontWeight: 700, mb: 0.75 }}>
          Candidate Comparison
        </Typography>
        <Typography variant="body2" color="text.secondary">
          Candidate comparison unavailable for this run.
        </Typography>
      </Paper>
    );
  }

  const normalizedTask = String(taskType ?? '').toLowerCase();
  const normalizedMetric = String(metric ?? '').toLowerCase();
  const isRegression = normalizedTask === 'regression' || normalizedMetric === 'r2';
  const metricLabel = isRegression ? 'R²' : 'Accuracy';
  const countBy = (predicate) => candidates.filter(predicate).length;
  const statusesAvailable = candidates.every(
    (candidate) => firstAvailableValue(candidate.status) !== undefined,
  );
  const promotionStatesAvailable = candidates.every(
    (candidate) => firstAvailableValue(candidate.pruned, candidate.status) !== undefined,
  );
  const selectionFlagsAvailable = candidates.every(
    (candidate) => typeof candidate.selected === 'boolean',
  );
  const eligibilityFlagsAvailable = candidates.every(
    (candidate) => typeof candidate.pareto_eligible === 'boolean',
  );
  const frontierFlagsAvailable = candidates.every(
    (candidate) => typeof candidate.pareto_frontier === 'boolean',
  );
  const countStatuses = (status) => statusesAvailable
    ? formatDisplayValue(countBy(
      (candidate) => String(candidate.status).toLowerCase() === status,
    ))
    : 'Not available';
  const eligibleCount = firstAvailableValue(
    paretoSummary?.eligible_candidate_count,
    eligibilityFlagsAvailable
      ? countBy((candidate) => candidate.pareto_eligible === true)
      : undefined,
  );
  const frontierCount = firstAvailableValue(
    paretoSummary?.frontier_size,
    frontierFlagsAvailable
      ? countBy((candidate) => candidate.pareto_frontier === true)
      : undefined,
  );
  const summaryItems = [
    { label: 'Candidates', value: formatDisplayValue(candidates.length) },
    { label: 'Completed', value: countStatuses('completed') },
    {
      label: 'Pruned',
      value: promotionStatesAvailable
        ? formatDisplayValue(countBy((candidate) => candidate.pruned === true || String(candidate.status ?? '').toLowerCase() === 'pruned'))
        : 'Not available',
    },
    { label: 'Failed', value: countStatuses('failed') },
    { label: 'Pareto eligible', value: paretoSummary?.available === false ? 'Not available' : formatDisplayValue(eligibleCount) },
    { label: 'Pareto frontier', value: paretoSummary?.available === false ? 'Not available' : formatDisplayValue(frontierCount) },
    {
      label: 'Selected',
      value: selectionFlagsAvailable
        ? formatDisplayValue(countBy((candidate) => candidate.selected === true))
        : 'Not available',
    },
  ];

  return (
    <Paper
      elevation={0}
      sx={{
        mt: 3,
        p: { xs: 2, sm: 2.5 },
        borderRadius: 2,
        border: '1px solid #E2E8F0',
        backgroundColor: '#FFFFFF',
      }}
    >
      <Box sx={{ display: 'flex', alignItems: 'center', gap: 1, flexWrap: 'wrap', mb: 0.5 }}>
        <Typography variant="h5" sx={{ fontFamily: 'Inter', fontWeight: 700 }}>
          Candidate Comparison
        </Typography>
        <Tooltip title="Candidate comparisons use validation results only. Held-out test results are not used to rank or select candidates." arrow>
          <Box component="span" sx={{ display: 'inline-flex', color: 'text.secondary', cursor: 'help' }}>
            <CircleHelp size={17} aria-label="Candidate comparison information" />
          </Box>
        </Tooltip>
      </Box>
      <Typography variant="body2" color="text.secondary" sx={{ mb: 2 }}>
        Validation metric: {metricLabel}
        {candidateOrdering ? ` · ${candidateOrdering}` : ''}
      </Typography>

      <Box sx={{ display: 'flex', flexWrap: 'wrap', gap: { xs: 2, sm: 3 }, mb: 2 }}>
        {summaryItems.map((item) => (
          <SummaryItem key={item.label} {...item} />
        ))}
      </Box>

      <TableContainer sx={{ maxHeight: 560, overflowX: 'auto', borderRadius: 2, border: '1px solid #E2E8F0' }}>
        <Table size="small" stickyHeader aria-label="Candidate comparison table" sx={{ minWidth: 1300 }}>
          <TableHead>
            <TableRow>
              {[
                'Trial / Candidate',
                'Model',
                'Family',
                'Source',
                'Fidelity',
                'Resource',
                'Status',
                `Validation (${metricLabel})`,
                'Runtime',
                'Energy (Wh)',
                'Carbon (gCO2e)',
                'Pareto',
                'Selected',
              ].map((heading) => (
                <TableCell key={heading} sx={{ fontWeight: 700, whiteSpace: 'nowrap', bgcolor: '#F1F5F9' }}>
                  {heading}
                </TableCell>
              ))}
            </TableRow>
          </TableHead>
          <TableBody>
            {candidates.map((candidate, index) => {
              const candidateId = formatDisplayValue(candidate.candidate_id);
              const modelName = firstAvailableValue(candidate.estimator_name, candidate.model_family);
              const rowKey = firstAvailableValue(candidate.candidate_id, `${candidate.trial_id ?? 'candidate'}-${index}`);

              return (
                <TableRow
                  key={String(rowKey)}
                  hover
                  sx={candidate.selected === true ? { bgcolor: '#F0F7FF' } : undefined}
                >
                  <TableCell sx={{ whiteSpace: 'nowrap' }}>
                    <Typography variant="body2" sx={{ fontWeight: 700 }}>
                      {candidate.trial_id === null || candidate.trial_id === undefined
                        ? candidateId
                        : `Trial ${formatDisplayValue(candidate.trial_id)}`}
                    </Typography>
                    {candidate.trial_id !== null && candidate.trial_id !== undefined && (
                      <Typography variant="caption" color="text.secondary">{candidateId}</Typography>
                    )}
                  </TableCell>
                  <TableCell>{formatDisplayValue(modelName)}</TableCell>
                  <TableCell>{formatDisplayValue(candidate.model_family)}</TableCell>
                  <TableCell>{formatDisplayValue(candidate.source)}</TableCell>
                  <TableCell>{formatDisplayValue(candidate.fidelity)}</TableCell>
                  <TableCell sx={{ maxWidth: 180, overflowWrap: 'anywhere' }}>
                    {formatResourceAllocation(candidate.resource_allocation)}
                  </TableCell>
                  <TableCell><CandidateStatus candidate={candidate} /></TableCell>
                  <TableCell sx={{ whiteSpace: 'nowrap' }}>
                    {formatMetricScore(candidate.validation_score, isRegression)}
                  </TableCell>
                  <TableCell sx={{ whiteSpace: 'nowrap' }}>
                    {formatSeconds(candidate.duration_seconds)}
                  </TableCell>
                  <TableCell sx={{ whiteSpace: 'nowrap' }}>
                    {formatQuantity(candidate.energy_wh, candidate.energy_unit)}
                  </TableCell>
                  <TableCell sx={{ whiteSpace: 'nowrap' }}>
                    {formatQuantity(candidate.carbon_gco2e, candidate.carbon_unit)}
                  </TableCell>
                  <TableCell sx={{ minWidth: 170, maxWidth: 240, whiteSpace: 'normal', verticalAlign: 'top' }}>
                    <ParetoStatus
                      eligible={candidate.pareto_eligible}
                      frontier={candidate.pareto_frontier}
                    />
                    {candidate.pareto_exclusion_reason && (
                      <Typography
                        variant="caption"
                        color="text.secondary"
                        sx={{
                          display: 'block',
                          maxWidth: 220,
                          whiteSpace: 'normal',
                          overflowWrap: 'anywhere',
                          lineHeight: 1.4,
                          mt: 0.5,
                        }}
                      >
                        {formatParetoExclusionReason(candidate.pareto_exclusion_reason)}
                      </Typography>
                    )}
                  </TableCell>
                  <TableCell>
                    {candidate.selected === true ? (
                      <Chip size="small" icon={<Check size={14} />} color="success" label="Selected" />
                    ) : (
                      <Typography variant="body2" color="text.secondary">—</Typography>
                    )}
                  </TableCell>
                </TableRow>
              );
            })}
          </TableBody>
        </Table>
      </TableContainer>
    </Paper>
  );
}

export default CandidateComparison;
