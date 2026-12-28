# Known Limitations & Scientific Disclaimers

1. **No Demonstrated Trading Edge**: As documented in `docs/BENCHMARKS.md` and `docs/MODEL_CARD.md`, historical evaluations of TradeIntel's models on NSE equities did **not** beat naive baselines after Indian statutory transaction costs. TradeIntel defaults to `NO TRADE` until independent out-of-sample evidence justifies otherwise.
2. **Survivorship Bias**: Public NSE/BSE master catalogs reflect active listings; delisted, merged, or suspended historical equities are not reconstructed.
3. **Corporate-Action Adjustments**: Unadjusted NSE EOD bhavcopies require verified split/bonus/dividend factors. Where provider-adjusted histories restate past prices, TradeIntel flags conflicts rather than silently rewriting prior frozen forecast evaluations.
4. **Free Feed Delays & Gaps**: Public Yahoo Finance feeds carry ~15-minute market-hours delays, lack Indian F&O open interest, and cap intraday lookbacks (7 days for 1m, 60 days for 5m–1h).
5. **Small-Capital Cost Drag**: Under the ₹1,000 paper-trading constraint, fixed ₹15.93 sell-side DP charges and statutory taxes represent >1.5% round-trip drag on small positions, making most short-horizon setups negative-expectancy.
6. **Simulation vs. Exchange Microstructure**: Backtesting and paper replay do not model live order-book depth, partial fills, auction clearing, margin calls, or physical F&O settlement.
7. **Pretrained Foundation Model Overlap**: `Chronos-Bolt Tiny` lacks a verified pretraining date cutoff for Indian equities (`pretraining_cutoff_verified: false`); its outputs cannot be treated as unbiased historical validation.
8. **Not Financial Advice**: TradeIntel is research and educational software only.
