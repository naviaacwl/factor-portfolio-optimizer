#!/usr/bin/env python3
"""Market intelligence collector: news / Fed / earnings -> bounded alpha views.

Instead of relying on a hardcoded CSV alone, this tool lets the agent gauge
changing market conditions with live public sources, then translates them
into BOUNDED, point-in-time mu adjustments the deterministic QP can consume
via `run_optimization.py --views views.csv`.

Modes:
  live           : Federal Reserve press RSS + per-symbol Yahoo Finance
                   headline RSS + earnings-date flags (yfinance, optional).
                   Saves an append-only snapshot cache (point-in-time
                   history), views.csv, intel_report.md, market_intel.json.
  synthetic-demo : seeded SYNTHETIC events (clearly labeled) to exercise the
                   intel -> tilt -> optimizer path offline. Never presented
                   as real news.

Usage (from the project root):
  python scripts/fetch_market_intel.py --inputs examples/real --out data/intel
  python scripts/fetch_market_intel.py --inputs examples/basic \
      --mode synthetic-demo --out outputs/intel_demo
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from fp_optimizer.data import InputValidationError, load_inputs_from_dir
from fp_optimizer.market_intel import (build_views, fetch_earnings_flags,
                                       fetch_fed_rss, fetch_yahoo_news,
                                       load_cache, render_intel_report,
                                       save_snapshot, synthetic_events)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="Collect point-in-time market intel and propose bounded "
                    "mu adjustments (views.csv).")
    ap.add_argument("--inputs", required=True,
                    help="input pack directory (tickers/factors/residuals)")
    ap.add_argument("--out", default="data/intel",
                    help="output directory for views/report/json (+ cache)")
    ap.add_argument("--mode", choices=["live", "synthetic-demo"],
                    default="live")
    ap.add_argument("--cache-dir", default=None,
                    help="snapshot cache dir (default: <out>/news_cache)")
    # view construction
    ap.add_argument("--scale", type=float, default=0.02,
                    help="news -> mu scale (annualized, before clipping)")
    ap.add_argument("--half-life-days", type=float, default=7.0)
    ap.add_argument("--max-adj", type=float, default=0.02,
                    help="hard clip on |mu adjustment| per asset")
    ap.add_argument("--as-of", default=None,
                    help="evaluation timestamp (default: now)")
    # collectors
    ap.add_argument("--since-days", type=int, default=120,
                    help="Fed items older than this are ignored")
    ap.add_argument("--max-items", type=int, default=10,
                    help="max headlines per symbol")
    ap.add_argument("--earnings-horizon-days", type=int, default=14)
    ap.add_argument("--suppress-earnings-days", type=int, default=7,
                    help="assets with earnings within N days get tilt=0")
    ap.add_argument("--no-earnings", action="store_true",
                    help="skip yfinance earnings-date lookup")
    # synthetic-demo
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--n-days", type=int, default=2000)
    ap.add_argument("--n-events", type=int, default=None)
    ap.add_argument("--informative-prob", type=float, default=0.6)
    args = ap.parse_args(argv)

    try:
        pi = load_inputs_from_dir(args.inputs)
    except InputValidationError as exc:
        print(f"[input error] {exc}")
        return 3

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(args.cache_dir) if args.cache_dir else out / "news_cache"
    tickers = [str(t) for t in pi.tickers]
    factors = [str(f) for f in pi.factor_names]
    generated_at = dt.datetime.now().astimezone().isoformat(timespec="seconds")

    items, failures, earnings = [], [], []
    if args.mode == "live":
        fed_items, fed_fail = fetch_fed_rss(since_days=args.since_days)
        items += fed_items
        failures += fed_fail
        print(f"[fed]    {len(fed_items)} policy items ({len(fed_fail)} failures)")

        symbols = tickers + [f for f in factors if f not in tickers]
        y_items, y_fail = fetch_yahoo_news(symbols, factors,
                                           max_items_per_symbol=args.max_items)
        items += y_items
        failures += y_fail
        print(f"[news]   {len(y_items)} headlines for {len(symbols)} symbols "
              f"({len(y_fail)} failures)")

        if not args.no_earnings:
            earnings, e_fail = fetch_earnings_flags(
                tickers, horizon_days=args.earnings_horizon_days)
            failures += e_fail
            print(f"[events] {len(earnings)} earnings flags within "
                  f"{args.earnings_horizon_days}d ({len(e_fail)} failures)")

        snap = save_snapshot(cache_dir, items, {
            "mode": "live", "generated_at": generated_at,
            "tickers": tickers, "factors": factors})
        print(f"[cache]  snapshot appended: {snap}")
        # point-in-time union of ALL cached snapshots (history accumulates)
        items, cache_fail = load_cache(cache_dir)
        failures += cache_fail
        print(f"[cache]  {len(items)} unique items across all snapshots")
        as_of = args.as_of
    else:
        from fp_optimizer.verify import make_synthetic_returns
        asset_rets, _ = make_synthetic_returns(pi, n_days=args.n_days,
                                               seed=args.seed)
        items = synthetic_events(pi, asset_rets, seed=args.seed,
                                 n_events=args.n_events,
                                 informative_prob=args.informative_prob)
        as_of = args.as_of or str(asset_rets.index.max().date())
        (out / "synthetic_events.json").write_text(json.dumps(
            {"LABELED": "SYNTHETIC — mechanism test only, NOT real news",
             "seed": args.seed,
             "items": [i.to_dict() for i in items]}, indent=1),
            encoding="utf-8")
        print(f"[synth]  {len(items)} SYNTHETIC events (seed={args.seed}) "
              f"saved to {out / 'synthetic_events.json'}")

    views, prov = build_views(
        pi, items, as_of=as_of, scale=args.scale,
        half_life_days=args.half_life_days, max_adj=args.max_adj,
        earnings_flags=earnings,
        earnings_horizon_days=args.suppress_earnings_days)

    views.to_csv(out / "views.csv", index=False)
    meta = {"mode": args.mode, "generated_at": generated_at,
            "tickers": tickers, "factors": factors,
            "cache_dir": str(cache_dir) if args.mode == "live" else None}
    (out / "market_intel.json").write_text(json.dumps(
        {"meta": meta, "views_provenance": prov,
         "n_items": len(items), "failures": failures,
         "earnings_flags": earnings}, indent=1, default=str),
        encoding="utf-8")
    report = render_intel_report(meta, items, views, prov, earnings, failures)
    (out / "intel_report.md").write_text(report, encoding="utf-8")

    print()
    print(report)
    print("\n[saved]")
    for f in ("views.csv", "intel_report.md", "market_intel.json"):
        print(f"  {out / f}")
    print("\nNext: python scripts/run_optimization.py --inputs "
          f"{args.inputs} --views {out / 'views.csv'} "
          "--output outputs/run_with_views --print-report")

    if args.mode == "live" and not items:
        print("\n[warn] ALL collectors failed or returned nothing — no views "
              "proposed. Check network/proxies; nothing was fabricated.")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
