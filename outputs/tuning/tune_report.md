# News Signal Tuning Report (design/test discipline)

- Generated: 2026-12-03T01:33:46+08:00
- Data: **SYNTHETIC** returns (seed 99) + **SYNTHETIC** events (seed 7, informative_prob 0.6) — mechanism demonstration, not real-market evidence.
- Split: design 2018-01-02..2022-08-08 (60%), test thereafter (evaluated ONCE).
- Grid (pre-registered): multipliers [0.0, 0.5, 1.0, 2.0] × base scale 0.02; half-life 7.0d; clip ±0.02.
- Selection rule (fixed before running): max design Sharpe; ties -> smaller scale.
- **Selected multiplier: 2.0**

## Design grid (selection window)

 scale_mult  scale  design_sharpe  design_return
        0.0   0.00        -0.0488        -0.1572
        0.5   0.01        -0.0462        -0.1548
        1.0   0.02        -0.0452        -0.1539
        2.0   0.04        -0.0433        -0.1522

## Test window (single evaluation, post-selection)

                    variant  test_sharpe  test_return  test_active_vs_1N
  qp_news (chosen mult 2.0)       0.8128       0.5704            -0.1545
qp_news (scale 0 = no news)       0.7867       0.5448            -0.1801
      equal_weight_1_over_N       0.9665       0.7249             0.0000

## Disclosure

- The test window never influenced the selection; the full grid is shown.
- Benchmarks on the same schedule/costs: buy-and-hold of w_b and rebalanced 1/N.
- If the tuner selected 0, that IS the honest result: no exploitable signal in these (synthetic) events under these costs.
- Real-news tuning requires an accumulated point-in-time cache (data/intel/news_cache); until then this validates the mechanism only.