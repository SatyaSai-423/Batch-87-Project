const UNAVAILABLE_VALUES = new Set([
  '',
  'nan',
  'null',
  'undefined',
  'n/a',
  'na',
  'unavailable',
  'not available',
  'none',
]);

export function firstAvailableValue(...values) {
  return values.find((value) => {
    if (typeof value === 'number') return Number.isFinite(value);
    if (typeof value === 'boolean') return true;
    if (typeof value === 'string') {
      return !UNAVAILABLE_VALUES.has(value.trim().toLowerCase());
    }
    if (Array.isArray(value)) return value.length > 0;
    if (value && typeof value === 'object') return Object.keys(value).length > 0;
    return false;
  });
}

export function formatDisplayValue(value, unavailable = 'Unavailable') {
  const availableValue = firstAvailableValue(value);
  if (availableValue === undefined) return unavailable;
  if (typeof availableValue === 'boolean') return availableValue ? 'Yes' : 'No';
  if (typeof availableValue === 'object') return JSON.stringify(availableValue);
  return String(availableValue);
}

export function formatSeconds(value) {
  return typeof value === 'number' && Number.isFinite(value)
    ? `${value.toFixed(2)} s`
    : 'Unavailable';
}

export function formatPercentage(value) {
  return typeof value === 'number' && Number.isFinite(value)
    ? `${value.toFixed(2)}%`
    : 'Unavailable';
}

export function formatMetricScore(value, isRegression) {
  if (typeof value !== 'number' || !Number.isFinite(value)) return 'Unavailable';
  return isRegression ? value.toFixed(3) : `${(value * 100).toFixed(2)}%`;
}

export function formatQuantity(value, unit) {
  if (typeof value !== 'number' || !Number.isFinite(value)) return 'Unavailable';
  const formattedValue = value.toLocaleString(undefined, { maximumSignificantDigits: 8 });
  return `${formattedValue} ${formatDisplayValue(unit, 'Not available')}`;
}

export function formatProvenanceValue(value) {
  return formatDisplayValue(value, 'Not available');
}
