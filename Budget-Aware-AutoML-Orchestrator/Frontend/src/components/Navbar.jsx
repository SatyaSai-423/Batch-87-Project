import { AppBar, Toolbar, Typography, Button, Box, Container } from '@mui/material';
import { Brain, LayoutDashboard, Upload as UploadIcon, BarChart3, History } from 'lucide-react';
import { Link, useLocation } from 'react-router-dom';

const navItems = [
  { label: 'Dashboard', path: '/', icon: LayoutDashboard },
  { label: 'Upload', path: '/upload', icon: UploadIcon },
  { label: 'Results', path: '/results', icon: BarChart3 },
  { label: 'History', path: '/history', icon: History },
];

function Navbar() {
  const location = useLocation();

  return (
    <AppBar
      position="sticky"
      elevation={0}
      color="transparent"
      sx={{
        backgroundColor: '#FFFFFF',
        borderBottom: '1px solid #E2E8F0',
        boxShadow: '0 1px 3px rgba(16,42,67,0.05)',
      }}
    >
      <Container maxWidth="xl">
        <Toolbar
          disableGutters
          sx={{
            gap: { xs: 1, md: 2 },
            py: 1,
            flexWrap: { xs: 'wrap', md: 'nowrap' },
          }}
        >
        <Box sx={{ display: 'flex', alignItems: 'center', gap: 1.5, mr: { md: 'auto' } }}>
            <Box
              sx={{
                width: 44,
                height: 44,
                borderRadius: '10px',
                backgroundColor: '#102A43',
                display: 'flex',
                alignItems: 'center',
                justifyContent: 'center',
                boxShadow: '0 2px 6px rgba(16,42,67,0.16)',
              }}
            >
              <Brain size={24} color="#fff" />
            </Box>
            <Box>
              <Typography variant="h6" sx={{ fontFamily: 'Inter', fontWeight: 700, lineHeight: 1, fontSize: '1.1rem' }}>
                BudgetAware
              </Typography>
              <Typography variant="caption" sx={{ color: 'text.secondary', fontWeight: 500, letterSpacing: 1 }}>
                AutoML
              </Typography>
            </Box>
          </Box>

          <Box
            component="nav"
            aria-label="Main navigation"
            sx={{
              display: 'flex',
              gap: 0.25,
              width: { xs: '100%', md: 'auto' },
              minWidth: 0,
              overflowX: 'auto',
              pb: { xs: 0.5, md: 0 },
              justifyContent: { xs: 'flex-start', md: 'flex-end' },
              '& .MuiButton-root': { flexShrink: 0 },
            }}
          >
            {navItems.map((item) => {
              const active = location.pathname === item.path;
              const Icon = item.icon;
              return (
                <Button
                  key={item.path}
                  component={Link}
                  to={item.path}
                  aria-current={active ? 'page' : undefined}
                  startIcon={<Icon size={16} />}
                  sx={{
                    px: { xs: 1, sm: 2 },
                    py: 0.75,
                    borderRadius: 2,
                    fontSize: { xs: '0.75rem', sm: '0.875rem' },
                    color: active ? '#1769AA' : 'text.secondary',
                    backgroundColor: active ? '#EAF3FC' : 'transparent',
                    borderBottom: active ? '2px solid #1769AA' : '2px solid transparent',
                    fontWeight: active ? 600 : 500,
                    transition: 'color 160ms ease, background 160ms ease',
                    '&:hover': {
                      backgroundColor: '#F0F7FF',
                      color: '#1769AA',
                    },
                  }}
                >
                  {item.label}
                </Button>
              );
            })}
          </Box>
        </Toolbar>
      </Container>
    </AppBar>
  );
}

export default Navbar;
