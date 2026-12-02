# factor-portfolio-optimizer (Finance with AI Agents — final project)

Benchmark-relative factor portfolio construction via **convex Quadratic
Programming**: takes asset expected returns, factor loadings, factor
covariance, and benchmark weights; produces **optimized portfolio weights**
and an **active-factor compliance report**.

Built with WorkSwarm (JiuwenSwarm agent) for the HKUST *Finance with AI
Agents* course. Part of the [openJiuwen / JiuwenSwarm](https://github.com/openJiuwen-ai/jiuwenswarm) ecosystem.

---

**Finance user, task, and supported scope:**
For a quantitative portfolio analyst: construct benchmark-relative portfolio
weights that trade off tracking error, active factor exposures, and
single-stock concentration, with a machine-checked compliance report for
every active tilt. Scope: static single-period optimization, long-only by
default (configurable), factor-model covariance with shrinkage
regularization. Out of scope: multi-period rebalancing optimization, live
trading, transaction-cost modeling beyond an optional turnover cap.

**Required software/model access and tested versions:**
Python 3.9+ (verified end-to-end on Python 3.9.6 with numpy 2.0.2, pandas
2.3.3, scipy 1.13.1, cvxpy 1.7.5 / OSQP); optional `matplotlib` (backtest
charts) and `yfinance` (only to *refresh* the bundled real-data snapshot) —
see `requirements.txt`. Developed via WorkSwarm on macOS.

**Input files/fields, units, sources, and data-access instructions:**
An input-pack directory (see `examples/basic/` and its `data_dictionary.md`):

| File | Fields | Units |
|---|---|---|
| `expected_returns.csv` | `ticker,mu` | annual decimals (0.10 = 10%) |
| `factor_loadings.csv` | `ticker,<factor cols>` | exposures (B) |
| `factor_covariance.csv` | `factor,<factor cols>` | annual, symmetric PSD (F) |
| `benchmark_weights.csv` | `ticker,weight` | fractions, sum = 1.0 |
| `residual_variance.csv` | `ticker,residual_variance` | annual (D) |
| `config.json` | optimizer configuration | optional |

The included example pack is **synthetic** (hand-constructed, with a
deliberately near-collinear factor pair). Real-data mode:
`python scripts/prepare_inputs.py yfinance ...` downloads public Yahoo
Finance data and records provenance (tickers, window, retrieval time,
adjustment setting) in `provenance.json`.

**Bundled real-data snapshot (no network needed).** Two kinds of real data
ship in the repo so every reported number reproduces offline:

| Path | Contents |
|---|---|
| `data/market/` | Raw snapshot: `prices.csv`, `factors.csv`, `benchmark_weights.csv`, `provenance.json` — Yahoo Finance adjusted daily closes, 12 US large-caps + SPY/QQQ/IWM, **2015-01-02 → 2026-11-16**, `auto_adjust=True`, retrieved **2026-11-17T16:21:02+08:00** |
| `examples/real/` | Derived input pack estimated from that snapshot (OLS loadings, factor covariance, residual variances, historical-mean μ) |

Because the snapshot is committed, `run_backtest.py --mode market` runs with no
internet access. Adjusted closes are revised whenever a later dividend or split
occurs, so re-fetching will shift prices slightly — **quote the retrieval date
when reporting results**.

**How to start:**

```bash
pip install -r requirements.txt

# 1) optimize the bundled synthetic example
python scripts/run_optimization.py --inputs examples/basic --output outputs/run1 --print-report

# 2) run the full independent verification suite
python scripts/run_verification.py --inputs examples/basic

# 3) walk-forward backtest (rolling re-estimation, quarterly rebalancing, 10bp costs)
python scripts/run_backtest.py --inputs examples/basic --output outputs/backtest --plot

# 4) real-data optimize + backtest, using the BUNDLED snapshot (offline)
python scripts/run_optimization.py --inputs examples/real --output outputs/run_real --print-report
python scripts/run_backtest.py --mode market --prices data/market/prices.csv \
    --factors data/market/factors.csv --benchmark-csv data/market/benchmark_weights.csv \
    --config examples/real/config.json --output outputs/backtest_market --plot

# 5) market intelligence (optional, network) — live Fed/news/earnings → bounded views → optimize WITH views
python scripts/fetch_market_intel.py --inputs examples/real --out data/intel
python scripts/run_optimization.py --inputs examples/real --views data/intel/views.csv \
    --output outputs/run_real_news --print-report
# offline mechanism demo (labeled SYNTHETIC events) + disciplined signal tuner:
python scripts/run_backtest.py --inputs examples/basic --synthetic-news 7 \
    --output outputs/backtest_news --plot
python scripts/tune_news_signal.py --inputs examples/basic --grid 0,0.5,1,2 --out outputs/tuning

# 6) OPTIONAL — refresh the snapshot and rebuild the pack from scratch (network)
python scripts/fetch_market_data.py \
    --tickers AAPL,MSFT,GOOGL,AMZN,NVDA,JPM,JNJ,XOM,PG,KO,HD,MRK \
    --factors SPY,QQQ,IWM --start 2015-01-01 --end 2026-11-17 --outdir data/market
python scripts/prepare_inputs.py yfinance --outdir examples/real \
    --tickers AAPL,MSFT,GOOGL,AMZN,NVDA,JPM,JNJ,XOM,PG,KO,HD,MRK \
    --factors SPY,QQQ,IWM --start 2015-01-01 --end 2026-11-17 \
    --max-weight 0.15 --default-tilt-bound 0.10
python scripts/run_optimization.py --inputs examples/real --output outputs/run_real --print-report
python scripts/run_backtest.py --mode market --prices data/market/prices.csv \
    --factors data/market/factors.csv --benchmark-csv data/market/benchmark_weights.csv \
    --config examples/real/config.json --output outputs/backtest_market --plot
```

**One small example and its expected checks:**
`examples/basic` — 8 synthetic assets, 3 factors (MKT, F2≈collinear with MKT,
F3 independent). Expected after running:

- solver status `optimal`, compliance verdict **PASS**
- weights sum to 1.0 within 1e-6; every weight within [0, 0.30]
- every active tilt `B'(w − w_b)` inside its `config.json` bound
- verification suite: all checks pass, incl. brute-force and SLSQP
  cross-checks, the infeasible edge case (reported gracefully), and
  invalid-input rejection; artifacts in `outputs/verification/`

**Output files and what they mean:**

| File | Meaning |
|---|---|
| `weights.csv` | `ticker,weight,active_weight` (full precision) |
| `compliance_report.md` | human-readable verdict: per-factor tilt table, weight/concentration analytics, covariance-conditioning audit |
| `compliance.json` | same record, machine-readable |
| `evaluation_record.csv/.md` | compact evaluation record (case/expected/actual/pass-fail) |
| `baseline_comparison.csv` | optimized QP vs Equal-Weight (1/N) vs unregularized sample covariance on a design/test split |
| `backtest_summary.csv`, `equity_curves.csv`, `backtest_report.md`, `subperiod_breakdown.csv`, `backtest.png` | walk-forward backtest (rolling re-estimation + rebalancing + bps costs) across the four variants, plus a fixed-rule calendar-chunk sub-period table |
| `data/market/` | real-data mode: raw adjusted-close CSVs (assets + factor proxies), equal-weight benchmark CSV, `provenance.json` (retrieval timestamp, window, auto_adjust) |
| `data/intel/views.csv`, `intel_report.md`, `market_intel.json`, `news_cache/` | market intelligence: bounded mu adjustments with per-item audit trail, human-readable report, provenance, and the append-only point-in-time snapshot cache |
| `views_applied.csv` | written by `run_optimization.py --views`: the exact mu adjustments used in that run |
| `tune_report.md`, `tune_design_grid.csv`, `tune_test_once.csv` | design/test-disciplined news-signal tuner output (pre-registered grid, full disclosure) |

**How to verify/reproduce the important result:**
`python scripts/run_verification.py` re-reads the SAVED weights and RAW input
CSVs and recomputes every constraint with plain numpy (independent of the
optimizer's internals); cross-checks a hand-computable 3-asset instance
against exhaustive grid search and against scipy SLSQP; and writes the
evaluation record. See `report.md` §Evaluation.

**Known failures and limitations:**

- Expected returns and covariances are estimates; garbage in, garbage out.
  Historical-mean `mu` is a deliberately noisy default (documented).
- Single-period, buy-and-hold semantics in the baseline comparison; no
  transaction costs beyond the optional turnover cap.
- In-sample design-window estimation biases all optimized variants; the
  equal-weight reference is immune to it — this is why 1/N is the honest
  baseline.
- Infeasible constraint sets are reported (verdict `INFEASIBLE`), never
  silently relaxed.
- Market-intel layer: transparent lexicon heuristic (not semantic
  understanding); free RSS feeds serve RECENT items only, so real-news
  walk-forward requires the snapshot cache to accumulate first (mechanism
  tests use clearly labeled synthetic events); earnings DATES/flags only —
  transcripts are out of scope (no lawful key-free source). Views are
  bounded (±2% default) and applied only via the explicit `--views` opt-in.
- Not investment advice.

**Reused work, AI assistance, license, and attribution:**
Course materials: HKUST IEDA *Finance with AI Agents* (final project
instructions, Tutorials 1–3). Code was AI-assisted via WorkSwarm (agent
generated the package from the project specification; author reviewed design
choices). Libraries: numpy/pandas/scipy (BSD), cvxpy (Apache-2.0),
yfinance (Apache-2.0, optional). Project code: MIT (`LICENSE`).

**openJiuwen GitHub link; public project version:**
https://github.com/openJiuwen-ai/jiuwenswarm — Public repository:
_[your repo URL]_, exact commit: _[commit URL after push]_.

---

## Community contribution record

- **Contribution type/title:** Regular Skill — `factor-portfolio-optimizer`
  (`skills/factor-portfolio-optimizer/SKILL.md`). Reusable by anyone who needs
  benchmark-relative factor-constrained portfolio construction with a
  machine-checked compliance report.
- **Public GitHub URL + exact commit; package version:** _[fill after push]_;
  version 0.1.0.
- **README link to openJiuwen repository:** this file, top of page.
- **Fresh-run case, invocation, output, and verification:** _[fill after the
  fresh-conversation run on a NEW case, e.g. `prepare_inputs.py yfinance` with
  a different ticker universe and a new output folder]_
- **Peer reuse or self-reproduction (label which):** _[label honestly]_
- **GitHub publication date:** _[fill]_
- **Optional Hub/PR:** not attempted / _[status if attempted]_

## Repository layout

```
final-project/
├── README.md                  # this file (Appendix F template)
├── report.md                  # project report (→ report.pdf for submission)
├── requirements.txt
├── LICENSE
├── scripts/
│   ├── fp_optimizer/          # core package
│   │   ├── config.py          # OptimizerConfig (objective, regularization, bounds)
│   │   ├── data.py            # input packs, validation, OLS/yfinance/synthetic builders
│   │   ├── covariance.py      # factor-model Sigma, shrinkage, ridge, conditioning
│   │   ├── optimizer.py       # CVXPY convex QP
│   │   ├── compliance.py      # active-factor compliance report
│   │   ├── backtest.py        # walk-forward backtest (costs, drift, variants)
│   │   ├── market_intel.py    # point-in-time news/Fed/earnings → bounded views
│   │   └── verify.py          # independent verification suite
│   ├── run_optimization.py    # entry point: inputs → weights + report
│   ├── prepare_inputs.py      # entry point: build synthetic / yfinance packs
│   ├── fetch_market_data.py   # entry point: save raw yfinance price CSVs + provenance
│   ├── fetch_market_intel.py  # entry point: live intel → views.csv + report + cache
│   ├── tune_news_signal.py    # entry point: design/test-disciplined signal tuner
│   ├── run_backtest.py        # entry point: walk-forward backtest
│   └── run_verification.py    # entry point: full verification suite
├── examples/basic/            # lawful small synthetic example + data dictionary
├── examples/real/             # real-data pack (yfinance; generated, has provenance.json)
├── data/market/               # raw downloaded price CSVs (generated by fetch script)
├── data/intel/                # live intel snapshot: views, report, append-only news cache
├── skills/factor-portfolio-optimizer/   # reusable Skill package
└── outputs/                   # run artifacts (git-ignored; commit selected results)
```
