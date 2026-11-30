import { createTheme } from '@mui/material/styles';

const colors = {
  primary: '#1769AA',
  primaryDark: '#102A43',
  navy: '#0B1F33',
  secondary: '#3182CE',
  lightBlue: '#EAF3FC',
  softBlue: '#F0F7FF',
  background: '#F7F9FC',
  secondaryBackground: '#F1F5F9',
  paper: '#FFFFFF',
  text: '#172B4D',
  secondaryText: '#64748B',
  muted: '#94A3B8',
  border: '#E2E8F0',
  lightBorder: '#EDF2F7',
  success: '#16A34A',
  warning: '#F59E0B',
  error: '#DC2626',
  info: '#2563EB',
};

const theme = createTheme({
  palette: {
    mode: 'light',
    primary: {
      main: colors.primary,
      light: colors.secondary,
      dark: colors.primaryDark,
      contrastText: colors.paper,
    },
    secondary: {
      main: colors.secondary,
      light: colors.lightBlue,
      dark: colors.primaryDark,
      contrastText: colors.paper,
    },
    success: { main: colors.success },
    warning: { main: colors.warning },
    error: { main: colors.error },
    info: { main: colors.info },
    background: {
      default: colors.background,
      paper: colors.paper,
    },
    text: {
      primary: colors.text,
      secondary: colors.secondaryText,
      disabled: colors.muted,
    },
    divider: colors.border,
  },
  typography: {
    fontFamily: 'Inter, Manrope, sans-serif',
    h1: { fontWeight: 700, fontSize: '2rem', lineHeight: 1.2 },
    h2: { fontWeight: 700, fontSize: '1.875rem', lineHeight: 1.25 },
    h3: { fontWeight: 700, fontSize: '1.625rem', lineHeight: 1.3 },
    h4: { fontWeight: 700, fontSize: '1.75rem', lineHeight: 1.35 },
    h5: { fontWeight: 700, fontSize: '1.25rem', lineHeight: 1.4 },
    h6: { fontWeight: 600, fontSize: '1rem', lineHeight: 1.5 },
    subtitle1: { fontSize: '0.9375rem', fontWeight: 600 },
    subtitle2: { fontSize: '0.875rem', fontWeight: 600 },
    body1: { fontSize: '0.9375rem', lineHeight: 1.6 },
    body2: { fontSize: '0.875rem', lineHeight: 1.55 },
    caption: { fontSize: '0.8125rem', lineHeight: 1.45 },
    button: { textTransform: 'none', fontWeight: 600 },
  },
  shape: { borderRadius: 4 },
  components: {
    MuiCssBaseline: {
      styleOverrides: {
        '*': { boxSizing: 'border-box' },
        '::selection': { backgroundColor: colors.lightBlue, color: colors.primaryDark },
      },
    },
    MuiButton: {
      styleOverrides: {
        root: {
          minHeight: 40,
          borderRadius: 8,
          padding: '8px 16px',
          boxShadow: 'none',
          transition: 'background-color 160ms ease, border-color 160ms ease, box-shadow 160ms ease',
          '&:hover': { boxShadow: '0 2px 6px rgba(16, 42, 67, 0.12)' },
          '&:focus-visible': {
            outline: `3px solid ${colors.secondary}`,
            outlineOffset: 2,
          },
        },
        contained: {
          '&:hover': { boxShadow: '0 3px 8px rgba(16, 42, 67, 0.18)' },
        },
        outlined: {
          borderColor: colors.border,
          '&:hover': { borderColor: colors.primary, backgroundColor: colors.softBlue },
        },
      },
    },
    MuiCard: {
      styleOverrides: {
        root: {
          borderRadius: 12,
          backgroundColor: colors.paper,
          border: `1px solid ${colors.border}`,
          boxShadow: '0 1px 3px rgba(16, 42, 67, 0.06)',
        },
      },
    },
    MuiPaper: {
      styleOverrides: {
        root: {
          backgroundColor: colors.paper,
          backgroundImage: 'none',
          boxShadow: '0 1px 3px rgba(16, 42, 67, 0.06)',
        },
      },
    },
    MuiAccordion: {
      styleOverrides: {
        root: {
          borderRadius: '10px !important',
          border: `1px solid ${colors.border}`,
          boxShadow: '0 1px 3px rgba(16, 42, 67, 0.06)',
          '&:before': { display: 'none' },
        },
      },
    },
    MuiAppBar: {
      styleOverrides: {
        root: {
          backgroundColor: colors.paper,
          borderBottom: `1px solid ${colors.border}`,
          boxShadow: '0 1px 3px rgba(16, 42, 67, 0.05)',
        },
      },
    },
    MuiOutlinedInput: {
      styleOverrides: {
        root: {
          minHeight: 42,
          borderRadius: 8,
          backgroundColor: colors.paper,
          '& .MuiOutlinedInput-notchedOutline': { borderColor: colors.border },
          '&:hover .MuiOutlinedInput-notchedOutline': { borderColor: colors.secondary },
          '&.Mui-focused .MuiOutlinedInput-notchedOutline': {
            borderColor: colors.secondary,
            borderWidth: 2,
          },
        },
      },
    },
    MuiInputLabel: {
      styleOverrides: {
        root: {
          color: colors.secondaryText,
          '&.Mui-focused': { color: colors.primary },
        },
      },
    },
    MuiTableCell: {
      styleOverrides: {
        root: { borderBottom: `1px solid ${colors.lightBorder}` },
        head: {
          backgroundColor: colors.secondaryBackground,
          color: colors.primaryDark,
          fontWeight: 700,
        },
      },
    },
    MuiChip: {
      styleOverrides: {
        root: { borderRadius: 6, fontWeight: 600 },
      },
    },
    MuiSlider: {
      styleOverrides: {
        root: { color: colors.primary },
        thumb: { boxShadow: '0 1px 3px rgba(16, 42, 67, 0.2)' },
      },
    },
  },
});

export default theme;
