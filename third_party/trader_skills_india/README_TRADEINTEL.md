# NSE Day Trader research helpers in TradeIntel

Source: https://github.com/ankurgoels/trader-skills-india (MIT), derived from
https://github.com/Jakeschincariol/day-trader-skill (MIT). See LICENSE.
Retrieved 26 November 2026. These files are included project-locally, not
installed into the user's global Claude configuration.

Imported pure functions: scanner.find_setups, entry.evaluate, exit.compute,
timemachine.normalize_plan and timemachine.time_machine. TradeIntel supplies
observed Yahoo Finance candles through its existing provider. The skill's
networking, CLI writes and broker chain are not invoked.

Local changes to timemachine.py: accept full NSE tickers including ampersands
and digit-leading symbols; apply the Entry Timer's 15:00 last-entry cutoff to
the actual historical replay. The adapter additionally rejects incomplete
opening ranges and stale candles, and reports if an old entry has already
touched a stop or target. It never presents an old trigger as a fresh trade.

The Time Machine is a within-session simulation of a specified plan. Its
10,000 draws do not create 10,000 independent observations or establish live
forecast accuracy. Simulated odds are labelled separately from the daily
chart-analog model and its chronological test measurements.

NSE tick assumptions in the upstream exit planner are retained and are shown
as scenario levels only. Calendar years and late-session auction coverage
have the limits described in the included SKILL.md files. The app uses a
15:10 exit cutoff and requires complete continuous-session history.
