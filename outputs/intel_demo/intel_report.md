# Market Intelligence Report

- Mode: **synthetic-demo**  ·  generated 2026-12-03T01:29:24+08:00
- Universe: 8 assets · factors: MKT, F2, F3
- Items collected: 139  ·  failures: 0
- **SYNTHETIC EVENTS — mechanism demonstration only, NOT real market news.**

## Proposed bounded views (mu adjustments)

Rule: `mu_adj = clip(scale·trust·(idio + mkt_avg·beta_rel), ±0.02)`, half-life 7.0d, scale 0.02; items used 139/139 (point-in-time as of 2025-09-01 00:00:00).

| ticker | mu_adjustment | trust | beta_rel | reason |
|---|---|---|---|---|
| S01 | +0.0000 | 0.5429 | 1.05 | 2018-07-26 [synthetic] SYNTHETIC positive event for S01; 2019-03-08 [synthetic] SYNTHETIC negative event for S01 |
| S02 | +0.0049 | 0.4872 | 0.95 | 2019-06-19 [synthetic] SYNTHETIC negative event for S02; 2019-12-05 [synthetic] SYNTHETIC positive event for S02 |
| S03 | +0.0000 | 0.4419 | 1.2 | 2018-05-09 [synthetic] SYNTHETIC positive event for S03; 2018-10-12 [synthetic] SYNTHETIC positive event for S03 |
| S04 | +0.0000 | 0.5758 | 0.8 | 2018-05-28 [synthetic] SYNTHETIC positive event for S04; 2018-06-25 [synthetic] SYNTHETIC negative event for S04 |
| S05 | +0.0000 | 0.5135 | 1.1 | 2022-02-07 [synthetic] SYNTHETIC positive event for S05; 2022-06-28 [synthetic] SYNTHETIC positive event for S05 |
| S06 | +0.0006 | 0.4872 | 0.9 | 2018-04-29 [synthetic] SYNTHETIC positive event for S06; 2018-08-24 [synthetic] SYNTHETIC positive event for S06 |
| S07 | +0.0000 | 0.4043 | 1.3 | 2018-04-22 [synthetic] SYNTHETIC negative event for S07; 2018-08-17 [synthetic] SYNTHETIC positive event for S07 |
| S08 | +0.0000 | 0.5429 | 0.7 | 2018-12-12 [synthetic] SYNTHETIC negative event for S08; 2019-01-18 [synthetic] SYNTHETIC positive event for S08 |

---
*Heuristic lexicon scores; bounded, decayed, risk-shrunk. Not investment advice. Earnings transcripts are out of scope (no lawful key-free source) — dates/headlines only. Real-news history accumulates via the snapshot cache; synthetic items are labeled and for mechanism tests only.*