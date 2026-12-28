## Summary

<!-- Describe what this PR changes and why. -->

## Type of Change

- [ ] Bug fix (non-breaking)
- [ ] New feature or research metric
- [ ] Refactor / cleanup
- [ ] Documentation update
- [ ] Tests / CI

## Scientific, Risk & Security Checklist

- [ ] Live trading remains strictly disabled (`paper_only = true`, `live_execution_enabled = false`)
- [ ] No look-ahead bias, temporal leakage, or target leakage introduced
- [ ] All backtesting/risk changes preserve Indian statutory cost modeling and whole-share sizing
- [ ] No secrets, credentials, `.sqlite3` journals, `.parquet` datasets, or machine-specific paths included
- [ ] Unit/regression tests added or updated, and full relevant test suite passes locally
