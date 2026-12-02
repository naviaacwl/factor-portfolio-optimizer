#!/usr/bin/env python3
"""Signal-weight tuner with STRICT design/test discipline.

Refines the news->tilt signal weight (the `scale` multiplier) without
data-snooping:

  1. A PRE-REGISTERED grid of scale multipliers is evaluated on the DESIGN
     window only (first --design-frac of the simulated history).
  2. The best design-window Sharpe selects ONE scale (ties -> smaller scale;
     rule fixed before running).
  3. The selected scale is evaluated EXACTLY ONCE on the later TEST window,
     against scale=0 (no news) and equal-weight 1/N.
  4. The FULL grid is disclosed for both windows in tune_report.md — the
     selection is reproducible and the test is never used to choose.

Data honesty: this runs on seeded SYNTHETIC returns + SYNTHETIC events
(clearly labeled, optionally weakly informative by construction) because no
lawful point-in-time real-news archive is bundled. Real-news tuning becomes
possible as data/intel/news_cache accumulates snapshots; the mechanism and
discipline are identical.

Usage (from the project root):
  python scripts/tune_news_signal.py --inputs examples/basic \
      --grid 0,0.5,1,2 --design-frac 0.6 --out outputs/tuning
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from fp_optimizer.backtest import BacktestConfig, _run_variant
from fp_optimizer.config import ConfigError, OptimizerConfig
from fp_optimizer.data import InputValidationError, load_inputs_from_dir
from fp_optimizer.market_intel import synthetic_events
from fp_optimizer.verify import make_synthetic_returns


def _sharpe(equity: pd.Series, ppy: int = 252) -> float:
    r = equity.pct_change().dropna()
    if len(r) < 20 or r.std() == 0:
        return float("nan")
    return float(r.mean() * ppy / (r.std() * (ppy ** 0.5)))


def _ret(equity: pd.Series) -> float:
    return float(equity.iloc[-1] / equity.iloc[0] - 1.0)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="Design/test-disciplined tuner for the news signal scale.")
    ap.add_argument("--inputs", default="examples/basic")
    ap.add_argument("--config", default=None)
    ap.add_argument("--grid", default="0,0.5,1,2",
                    help="comma-separated scale multipliers (pre-registered)")
    ap.add_argument("--base-scale", type=float, default=0.02)
    ap.add_argument("--half-life-days", type=float, default=7.0)
    ap.add_argument("--max-adj", type=float, default=0.02)
    ap.add_argument("--design-frac", type=float, default=0.6)
    ap.add_argument("--n-days", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=99,
                    help="seed for the synthetic return paths")
    ap.add_argument("--events-seed", type=int, default=7,
                    help="seed for the synthetic event generator")
    ap.add_argument("--informative-prob", type=float, default=0.6)
    ap.add_argument("--train-window", type=int, default=504)
    ap.add_argument("--rebalance-freq", type=int, default=63)
    ap.add_argument("--cost-bps", type=float, default=10.0)
    ap.add_argument("--out", default="outputs/tuning")
    args = ap.parse_args(argv)

    try:
        pi = load_inputs_from_dir(args.inputs)
        cfg_path = Path(args.config) if args.config else Path(args.inputs) / "config.json"
        cfg = (OptimizerConfig.from_json(cfg_path) if cfg_path.exists()
               else OptimizerConfig())
    except (InputValidationError, ConfigError) as exc:
        print(f"[input/config error] {exc}")
        return 3

    grid = sorted({float(x) for x in str(args.grid).split(",") if x.strip() != ""})
    if not grid or grid[0] < 0:
        print("[error] --grid must be a non-empty list of non-negative numbers")
        return 3

    asset_rets, factor_rets = make_synthetic_returns(pi, n_days=args.n_days,
                                                     seed=args.seed)
    events = synthetic_events(pi, asset_rets, seed=args.events_seed,
                              informative_prob=args.informative_prob)
    w_b = pd.Series(pi.w_b, index=[str(t) for t in pi.tickers])
    bt = BacktestConfig(train_window=args.train_window,
                        rebalance_freq=args.rebalance_freq,
                        cost_bps=args.cost_bps)

    T = len(asset_rets)
    design_end = asset_rets.index[min(int(args.design_frac * T), T - 1) - 1]
    print(f"[split] design: {asset_rets.index[0].date()} .. {design_end.date()}"
          f"  |  test: after {design_end.date()} .. {asset_rets.index[-1].date()}")
    print(f"[data]  SYNTHETIC returns seed={args.seed}; SYNTHETIC events "
          f"seed={args.events_seed} (informative_prob={args.informative_prob})")

    def run(scale_mult, frame_a, frame_f):
        params = {"scale": scale_mult * args.base_scale,
                  "half_life_days": args.half_life_days,
                  "max_adj": args.max_adj}
        vr, _to, _c = _run_variant(
            "qp_news", frame_a, frame_f, w_b, cfg, bt, "qp_news",
            news=events, news_params=params)
        return vr.equity

    # ---- 1) design-window grid (selection happens ONLY here) ----
    a_d, f_d = asset_rets.loc[:design_end], factor_rets.loc[:design_end]
    bench_d, _, _ = _run_variant("bench", a_d, f_d, w_b, cfg, bt, "benchmark")
    ew_d, _, _ = _run_variant("ew", a_d, f_d, w_b, cfg, bt, "equal_weight")
    rows = []
    for m in grid:
        eq = run(m, a_d, f_d)
        rows.append({"scale_mult": m, "scale": round(m * args.base_scale, 5),
                     "design_sharpe": round(_sharpe(eq), 4),
                     "design_return": round(_ret(eq), 4)})
        print(f"[design] mult {m:>4}: sharpe {rows[-1]['design_sharpe']:+.4f}  "
              f"ret {rows[-1]['design_return']:+.2%}")
    design = pd.DataFrame(rows)
    # selection rule (fixed before running): max design_sharpe, ties -> smaller
    best = design.loc[design["design_sharpe"].idxmax()]
    chosen = float(best["scale_mult"])
    print(f"[select] chosen multiplier {chosen} (max design Sharpe; "
          f"ties -> smaller). TEST window evaluated once, next.")

    # ---- 2) test window: chosen vs scale=0 vs 1/N, evaluated ONCE ----
    full = {m: run(m, asset_rets, factor_rets) for m in {chosen, 0.0}}
    bench_f, _, _ = _run_variant("bench", asset_rets, factor_rets, w_b, cfg,
                                 bt, "benchmark")
    ew_f, _, _ = _run_variant("ew", asset_rets, factor_rets, w_b, cfg, bt,
                              "equal_weight")
    test_rows = []
    for label, eq in [
            (f"qp_news (chosen mult {chosen})", full[chosen]),
            ("qp_news (scale 0 = no news)", full[0.0]),
            ("equal_weight_1_over_N", ew_f.equity)]:
        seg = eq.loc[design_end:]
        test_rows.append({"variant": label,
                          "test_sharpe": round(_sharpe(seg), 4),
                          "test_return": round(_ret(seg), 4)})
    test = pd.DataFrame(test_rows)
    ew_seg_ret = _ret(ew_f.equity.loc[design_end:])
    test["test_active_vs_1N"] = [round(r["test_return"] - ew_seg_ret, 4)
                                 for r in test_rows]
    print("\n[test] (evaluated once, after selection)")
    print(test.to_string(index=False))

    # ---- 3) report with FULL disclosure ----
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    design.to_csv(out / "tune_design_grid.csv", index=False)
    test.to_csv(out / "tune_test_once.csv", index=False)
    lines = [
        "# News Signal Tuning Report (design/test discipline)",
        "",
        f"- Generated: {dt.datetime.now().astimezone().isoformat(timespec='seconds')}",
        f"- Data: **SYNTHETIC** returns (seed {args.seed}) + **SYNTHETIC** events "
        f"(seed {args.events_seed}, informative_prob {args.informative_prob}) — "
        "mechanism demonstration, not real-market evidence.",
        f"- Split: design {asset_rets.index[0].date()}..{design_end.date()} "
        f"({args.design_frac:.0%}), test thereafter (evaluated ONCE).",
        f"- Grid (pre-registered): multipliers {grid} × base scale {args.base_scale}; "
        f"half-life {args.half_life_days}d; clip ±{args.max_adj}.",
        f"- Selection rule (fixed before running): max design Sharpe; ties -> smaller scale.",
        f"- **Selected multiplier: {chosen}**",
        "",
        "## Design grid (selection window)",
        "",
        design.to_string(index=False),
        "",
        "## Test window (single evaluation, post-selection)",
        "",
        test.to_string(index=False),
        "",
        "## Disclosure",
        "",
        "- The test window never influenced the selection; the full grid is shown.",
        "- Benchmarks on the same schedule/costs: buy-and-hold of w_b and rebalanced 1/N.",
        "- If the tuner selected 0, that IS the honest result: no exploitable signal "
        "in these (synthetic) events under these costs.",
        "- Real-news tuning requires an accumulated point-in-time cache "
        "(data/intel/news_cache); until then this validates the mechanism only.",
    ]
    (out / "tune_report.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"\n[saved] {out}/tune_report.md, tune_design_grid.csv, tune_test_once.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
