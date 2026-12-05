# CBB edge finder
Daily GitHub Action: downloads hoopR box scores, fetches market lines from ESPN's public scoreboard feed (no API key),
refits the odds-ratio model, rewrites `index.html` (serve with GitHub Pages) and logs lines + predictions for future backtests.
Optional: add `data/injuries.csv` (team,player,status) to override the automatic absence flags. Run "Actions > daily-predictions > Run workflow" to test.

## Recalibration and closing-line value
- `recalibrate.py` runs inside the daily job but is self-gated: it acts only if 28+ days have passed and 300+ new games are graded. It nudges margin bias, total bias, margin stretch and the two sigmas, shrunk toward current values and capped. Hyperparameters stay fixed and are re-tuned by hand once per offseason. Try it with `python recalibrate.py --dry --force`.
- `clv.py` compares the first line the job saw with the last one before tip, reporting closing-line value for flagged plays and whether big line moves continue or revert. Shown on the Results tab.

## Stage-C adjustments (extras.py)
Conference prior, incoming-transfer value and a pace stretch on totals, found by leave-one-season-out testing on 2023-26 walk-forward residuals. Gains are small (about 0.03 pt of margin error overall, about 0.08 in games with few results so far) and fade as the season goes on. Coefficients are shrunk about 20% from the fitted values (params.json: k_conf, k_tr, k_pace, xtra_tau). A team-specific home-court term was tested and dropped (no consistent gain).
