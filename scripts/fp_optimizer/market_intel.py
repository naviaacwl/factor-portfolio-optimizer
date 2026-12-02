"""Market intelligence layer: point-in-time news / Fed / earnings -> bounded alpha tilts.

Instead of relying on a hardcoded CSV alone, an agent can run this module's
collectors to gauge changing market conditions (Federal Reserve press feed,
per-ticker financial news RSS, earnings-date flags) and translate them into
BOUNDED, auditable adjustments of the optimizer's expected-return input.

Design rules (same discipline as the rest of the project):
  * Deterministic: every score comes from an explicit lexicon rule and is
    traceable to named evidence (headline, URL, timestamp). No hidden
    judgment inside the numbers.
  * Point-in-time: consumers must pass ``as_of``; only items published on or
    before that timestamp may influence a decision. The snapshot cache is
    append-only, so history accumulates honestly.
  * Bounded: |mu adjustment| <= max_adj (default 2% annualized) no matter how
    loud the news; stale news decays exponentially (default half-life 7 days).
  * Risk-aware cross-reference: per-name trust shrinks with idiosyncratic
    variance (residual_var from the factor model), and market-level events
    spread across names proportionally to their market beta from B.
  * Graceful: a failing collector is recorded in ``failures`` and reported --
    never fabricated around.

Honest scope notes:
  * Free RSS endpoints serve RECENT headlines only; there is no long
    point-in-time news history locally. Real-news walk-forward becomes
    possible as the cache accumulates; ``synthetic_events`` (clearly labeled)
    exists to test the mechanism end-to-end meanwhile.
  * Earnings *transcripts* have no lawful key-free source; this layer uses
    earnings DATES/headline-level flags via yfinance when available and
    reports unavailability otherwise. Transcript parsing is a documented
    extension point, not a silent gap.
"""
from __future__ import annotations

import dataclasses
import json
import re
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from xml.etree import ElementTree

import numpy as np
import pandas as pd

USER_AGENT = ("Mozilla/5.0 (compatible; fp-optimizer-intel/0.1; "
              "academic final-project use; see repository README)")
HTTP_TIMEOUT = 15

FED_RSS_URL = "https://www.federalreserve.gov/feeds/press_all.xml"
YAHOO_RSS_URL = ("https://feeds.finance.yahoo.com/rss/2.0/headline"
                 "?s={ticker}&region=US&lang=en-US")

# --- deterministic lexicons (small, explicit, auditable) --------------------
POSITIVE_WORDS = {
    "beat", "beats", "upgrade", "upgraded", "upgrades", "rally", "rallies",
    "gain", "gains", "record", "strong", "boost", "boosts", "soar", "soars",
    "jump", "jumps", "bullish", "outperform", "outperforms", "surge",
    "surges", "climb", "climbs", "rise", "rises", "growth", "profit",
    "profits", "optimism", "positive",
}
NEGATIVE_WORDS = {
    "miss", "misses", "downgrade", "downgraded", "downgrades", "fall",
    "falls", "drop", "drops", "plunge", "plunges", "weak", "cut", "cuts",
    "bearish", "underperform", "underperforms", "loss", "losses", "lawsuit",
    "probe", "recall", "warn", "warns", "warning", "slump", "slumps",
    "tumble", "tumbles", "fear", "fears", "crash", "crises", "crisis",
    "negative", "decline", "declines", "sink", "sinks", "slide", "slides",
}
FED_HAWKISH = {
    "raise", "raises", "hike", "hikes", "tighten", "tightening",
    "restrictive", "inflation",
}
FED_DOVISH = {
    "cut", "cuts", "lower", "lowers", "ease", "easing", "accommodative",
    "pause",
}
MACRO_WORDS = {
    "fed", "federal", "reserve", "fomc", "rates", "rate", "inflation",
    "cpi", "jobs", "unemployment", "payroll", "tariff", "tariffs",
    "economy", "recession", "treasury", "yield", "yields", "market",
    "markets", "stocks", "selloff",
}


class IntelError(RuntimeError):
    """Raised only for programmer errors (bad arguments), never for network
    failures -- those are collected and reported."""


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------
@dataclass
class NewsItem:
    source: str                      # 'fed' | 'yahoo' | 'earnings' | 'synthetic'
    title: str
    url: str
    published: Optional[pd.Timestamp]  # tz-naive UTC (normalized)
    tickers: List[str]
    score: float                     # [-1, +1], deterministic lexicon score
    matched: List[str]               # lexicon words that fired (audit trail)
    level: str                       # 'market' | 'idiosyncratic'

    def to_dict(self) -> Dict:
        d = dataclasses.asdict(self)
        d["published"] = (self.published.isoformat()
                          if self.published is not None else None)
        return d

    @classmethod
    def from_dict(cls, d: Dict) -> "NewsItem":
        pub = d.get("published")
        return cls(
            source=str(d.get("source", "")), title=str(d.get("title", "")),
            url=str(d.get("url", "")),
            published=pd.Timestamp(pub) if pub else None,
            tickers=list(d.get("tickers", [])),
            score=float(d.get("score", 0.0)),
            matched=list(d.get("matched", [])),
            level=str(d.get("level", "idiosyncratic")),
        )


def _norm_ts(ts) -> Optional[pd.Timestamp]:
    """Normalize any timestamp to tz-naive UTC so comparisons never raise."""
    if ts is None:
        return None
    try:
        t = pd.Timestamp(ts)
    except Exception:
        return None
    if t.tzinfo is not None:
        t = t.tz_convert("UTC").tz_localize(None)
    return t


def _http_get(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=HTTP_TIMEOUT) as resp:
        return resp.read()


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------
def score_headline(title: str) -> Tuple[float, List[str]]:
    """Deterministic lexicon score in [-1, 1] plus the words that fired."""
    words = re.findall(r"[a-z']+", title.lower())
    pos = [w for w in words if w in POSITIVE_WORDS]
    neg = [w for w in words if w in NEGATIVE_WORDS]
    n = len(pos) + len(neg)
    score = (len(pos) - len(neg)) / n if n else 0.0
    return float(score), pos + neg


def _fed_bias(title: str, text: str = "") -> Tuple[float, List[str]]:
    """Hawkish -> negative equity score; dovish -> positive. In [-1, 1]."""
    words = re.findall(r"[a-z']+", (title + " " + text).lower())
    hawk = [w for w in words if w in FED_HAWKISH]
    dove = [w for w in words if w in FED_DOVISH]
    n = len(hawk) + len(dove)
    score = (len(dove) - len(hawk)) / n if n else 0.0
    return float(score), hawk + dove


def classify_level(title: str, tickers: List[str],
                   factor_names: List[str]) -> str:
    words = set(re.findall(r"[a-z']+", title.lower()))
    if words & MACRO_WORDS:
        return "market"
    if tickers and all(t in set(factor_names) for t in tickers):
        return "market"
    return "idiosyncratic"


# ---------------------------------------------------------------------------
# Collectors (each returns (items, failures); failures are strings)
# ---------------------------------------------------------------------------
def fetch_fed_rss(since_days: int = 120,
                  factor_names: Optional[List[str]] = None
                  ) -> Tuple[List[NewsItem], List[str]]:
    """Federal Reserve press RSS -> market-level policy items."""
    items: List[NewsItem] = []
    failures: List[str] = []
    cutoff = (_norm_ts(datetime.now(timezone.utc)).normalize()
              - pd.Timedelta(days=since_days))
    try:
        raw = _http_get(FED_RSS_URL)
        root = ElementTree.fromstring(raw)
        for it in root.iter("item"):
            title = (it.findtext("title") or "").strip()
            link = (it.findtext("link") or "").strip()
            pub_raw = it.findtext("pubDate")
            desc = (it.findtext("description") or "")[:400]
            pub = None
            if pub_raw:
                try:
                    pub = _norm_ts(parsedate_to_datetime(pub_raw))
                except Exception:
                    pub = None
            if pub is not None and pub < cutoff:
                continue
            score, matched = _fed_bias(title, desc)
            items.append(NewsItem(
                source="fed", title=title, url=link, published=pub,
                tickers=[], score=score, matched=matched, level="market"))
    except (urllib.error.URLError, urllib.error.HTTPError, OSError,
            ElementTree.ParseError, ValueError) as exc:
        failures.append(f"fed_rss: {type(exc).__name__}: {exc}")
    return items, failures


def fetch_yahoo_news(symbols: List[str], factor_names: List[str],
                     max_items_per_symbol: int = 10
                     ) -> Tuple[List[NewsItem], List[str]]:
    """Per-symbol Yahoo Finance headline RSS -> scored items."""
    items: List[NewsItem] = []
    failures: List[str] = []
    for sym in symbols:
        url = YAHOO_RSS_URL.format(ticker=sym)
        try:
            raw = _http_get(url)
            root = ElementTree.fromstring(raw)
            count = 0
            for it in root.iter("item"):
                if count >= max_items_per_symbol:
                    break
                title = (it.findtext("title") or "").strip()
                link = (it.findtext("link") or "").strip()
                pub_raw = it.findtext("pubDate")
                pub = None
                if pub_raw:
                    try:
                        pub = _norm_ts(parsedate_to_datetime(pub_raw))
                    except Exception:
                        pub = None
                if not title:
                    continue
                score, matched = score_headline(title)
                level = classify_level(title, [sym], factor_names)
                items.append(NewsItem(
                    source="yahoo", title=title, url=link, published=pub,
                    tickers=[sym], score=score, matched=matched, level=level))
                count += 1
            if count == 0:
                failures.append(f"yahoo_news[{sym}]: feed returned no items")
        except (urllib.error.URLError, urllib.error.HTTPError, OSError,
                ElementTree.ParseError, ValueError) as exc:
            failures.append(f"yahoo_news[{sym}]: {type(exc).__name__}: {exc}")
    return items, failures


def fetch_earnings_flags(tickers: List[str], horizon_days: int = 14
                         ) -> Tuple[List[Dict], List[str]]:
    """Upcoming-earnings flags via yfinance (best effort; no transcripts)."""
    flags: List[Dict] = []
    failures: List[str] = []
    try:
        import yfinance as yf
    except ImportError:
        return [], ["earnings: yfinance not installed (optional dependency)"]
    today = datetime.now(timezone.utc).date()
    for t in tickers:
        try:
            cal = yf.Ticker(t).calendar
            dates = None
            if isinstance(cal, dict):
                dates = cal.get("Earnings Date")
            if not dates:
                failures.append(f"earnings[{t}]: no earnings date available")
                continue
            ed = dates[0] if isinstance(dates, (list, tuple)) else dates
            ed = pd.Timestamp(ed).date()
            days_until = (ed - today).days
            if 0 <= days_until <= horizon_days:
                flags.append({"ticker": t, "earnings_date": str(ed),
                              "days_until": int(days_until)})
        except Exception as exc:  # yfinance surfaces many exception types
            failures.append(f"earnings[{t}]: {type(exc).__name__}: {exc}")
    return flags, failures


# ---------------------------------------------------------------------------
# Snapshot cache (append-only, point-in-time)
# ---------------------------------------------------------------------------
def save_snapshot(out_dir, items: List[NewsItem], meta: Dict) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H%M%SZ")
    path = out / f"snapshot_{stamp}.json"
    payload = {"fetched_at_utc": stamp, "meta": meta,
               "items": [i.to_dict() for i in items]}
    path.write_text(json.dumps(payload, indent=1), encoding="utf-8")
    return path


def load_cache(cache_dir) -> Tuple[List[NewsItem], List[str]]:
    """Load and de-duplicate every snapshot in the cache directory."""
    d = Path(cache_dir)
    items: List[NewsItem] = []
    failures: List[str] = []
    if not d.exists():
        return [], [f"news cache not found: {d}"]
    seen = set()
    for p in sorted(d.glob("snapshot_*.json")):
        try:
            payload = json.loads(p.read_text(encoding="utf-8"))
            for raw in payload.get("items", []):
                ni = NewsItem.from_dict(raw)
                key = (ni.source, ni.url or ni.title)
                if key in seen:
                    continue
                seen.add(key)
                items.append(ni)
        except (json.JSONDecodeError, OSError, ValueError, KeyError) as exc:
            failures.append(f"cache[{p.name}]: {type(exc).__name__}: {exc}")
    return items, failures


# ---------------------------------------------------------------------------
# Views: news -> bounded mu adjustments (risk-aware, point-in-time)
# ---------------------------------------------------------------------------
def build_views(pi, items: List[NewsItem], as_of=None, *,
                scale: float = 0.02, half_life_days: float = 7.0,
                max_adj: float = 0.02,
                earnings_flags: Optional[List[Dict]] = None,
                earnings_horizon_days: int = 7,
                shrink_on_earnings: bool = True
                ) -> Tuple[pd.DataFrame, Dict]:
    """Translate point-in-time news into bounded per-asset mu adjustments.

    mu_adj_i = clip( scale * trust_i * (idio_i + mkt_avg * beta_rel_i),
                     -max_adj, +max_adj )

    * idio_i  = sum of decayed scores of idiosyncratic items naming asset i
    * mkt_avg = MEAN (not sum) of decayed market-level scores -- bounded
    * trust_i = median(residual_var) / (median + residual_var_i)
                -> high idiosyncratic risk shrinks the tilt (cross-reference
                   with the factor model's D)
    * beta_rel_i = beta_i / mean(beta) on the market factor (first of
                SPY/MKT if present, else factor 0) -- cross-reference with B
    * decay = 0.5 ** (age_days / half_life_days)
    * assets with earnings inside the horizon get their tilt suppressed to 0
      (binary-event rule, declared in advance).
    """
    tickers = [str(t) for t in pi.tickers]
    idx_of = {t: i for i, t in enumerate(tickers)}
    n = len(tickers)
    as_of = _norm_ts(as_of) if as_of is not None else _norm_ts(datetime.now(timezone.utc))

    # market factor column (convention: SPY or MKT if present, else first)
    fnames = [str(f) for f in pi.factor_names]
    if "SPY" in fnames:
        mcol = fnames.index("SPY")
    elif "MKT" in fnames:
        mcol = fnames.index("MKT")
    else:
        mcol = 0
    betas = np.asarray(pi.B, dtype=float)[:, mcol]
    mean_b = float(betas.mean())
    beta_rel = betas / mean_b if abs(mean_b) > 1e-9 else np.zeros(n)

    resid = np.asarray(pi.residual_var, dtype=float)
    med = float(np.median(resid)) if n else 0.0
    trust = (med / (med + resid)) if med > 0 else np.ones(n)

    acc_idio = np.zeros(n)
    mkt_sum = 0.0
    mkt_n = 0
    used = 0
    skipped_undated = 0
    evidence: Dict[str, List[str]] = {t: [] for t in tickers}
    for it in items:
        pub = _norm_ts(it.published)
        if pub is None:
            skipped_undated += 1
            continue
        if pub > as_of:            # POINT-IN-TIME guard
            continue
        age = max((as_of - pub).total_seconds() / 86400.0, 0.0)
        decay = 0.5 ** (age / max(half_life_days, 1e-9))
        used += 1
        if it.level == "market":
            mkt_sum += float(it.score) * decay
            mkt_n += 1
        else:
            for t in it.tickers:
                i = idx_of.get(str(t))
                if i is None:
                    continue
                acc_idio[i] += float(it.score) * decay
                if len(evidence[t]) < 3:
                    date_s = pub.strftime("%Y-%m-%d")
                    evidence[t].append(f"{date_s} [{it.source}] {it.title[:90]}")
    mkt_avg = (mkt_sum / mkt_n) if mkt_n else 0.0

    adj = scale * trust * (acc_idio + mkt_avg * beta_rel)
    adj = np.clip(adj, -max_adj, max_adj)

    # earnings suppression (declared rule)
    suppressed: List[str] = []
    if earnings_flags and shrink_on_earnings:
        soon = {f["ticker"] for f in earnings_flags
                if int(f.get("days_until", 99)) <= earnings_horizon_days}
        for t in soon:
            i = idx_of.get(t)
            if i is not None and abs(adj[i]) > 1e-12:
                suppressed.append(t)
                adj[i] = 0.0

    rows = []
    for i, t in enumerate(tickers):
        if abs(adj[i]) < 1e-12:
            continue
        reason = "; ".join(evidence[t][:2]) if evidence[t] else (
            f"market-level news (avg score {mkt_avg:+.2f}, beta_rel "
            f"{beta_rel[i]:.2f})")
        if t in suppressed:
            reason = "suppressed: earnings within horizon"
        rows.append({"ticker": t, "mu_adjustment": round(float(adj[i]), 6),
                     "trust": round(float(trust[i]), 4),
                     "beta_rel": round(float(beta_rel[i]), 4),
                     "reason": reason})
    views = pd.DataFrame(rows, columns=["ticker", "mu_adjustment", "trust",
                                        "beta_rel", "reason"])
    prov = {
        "as_of": str(as_of), "scale": scale, "half_life_days": half_life_days,
        "max_adj": max_adj, "n_items_available": len(items),
        "n_items_used": used, "n_skipped_undated": skipped_undated,
        "n_market_items": mkt_n, "market_factor": fnames[mcol] if fnames else None,
        "earnings_suppressed": suppressed,
    }
    return views, prov


def apply_views(pi, views, max_adj: float = 0.05):
    """Return (new_pi, applied_df) with mu += clipped adjustments.

    Never silent: the caller must disclose ``applied_df``.
    """
    if isinstance(views, (str, Path)):
        vdf = pd.read_csv(views)
    else:
        vdf = views.copy()
    if vdf is None or len(vdf) == 0 or "ticker" not in getattr(vdf, "columns", []):
        return pi, pd.DataFrame()
    if "mu_adjustment" not in vdf.columns:
        raise IntelError("views must contain columns: ticker, mu_adjustment")
    tickers = [str(t) for t in pi.tickers]
    adj = (vdf.assign(ticker=vdf["ticker"].astype(str))
              .set_index("ticker")["mu_adjustment"]
              .reindex(tickers).fillna(0.0).to_numpy(dtype=float))
    adj = np.clip(adj, -max_adj, max_adj)
    applied = pd.DataFrame({
        "ticker": tickers, "mu_before": np.asarray(pi.mu, dtype=float),
        "mu_adjustment": adj,
        "mu_after": np.asarray(pi.mu, dtype=float) + adj,
    })
    applied = applied[np.abs(applied["mu_adjustment"]) > 1e-12]
    if applied.empty:
        return pi, applied
    new_mu = np.asarray(pi.mu, dtype=float) + adj
    meta = dict(pi.metadata or {})
    meta["views_applied"] = {
        "n_adjusted": int(len(applied)),
        "max_abs_adjustment": float(np.abs(adj).max()),
        "source": "market_intel.build_views",
    }
    new_pi = dataclasses.replace(pi, mu=new_mu, metadata=meta)
    return new_pi, applied


# ---------------------------------------------------------------------------
# Synthetic events (mechanism testing only -- CLEARLY LABELED)
# ---------------------------------------------------------------------------
def synthetic_events(pi, asset_returns: Optional[pd.DataFrame] = None, *,
                     seed: int = 7, n_events: Optional[int] = None,
                     start=None, end=None,
                     informative_prob: float = 0.6) -> List[NewsItem]:
    """Seeded synthetic news events for testing the intel -> tilt -> QP path.

    If ``asset_returns`` is provided, a fraction (``informative_prob``) of the
    idiosyncratic events are made *informative by construction*: their sign
    matches the sign of that asset's subsequent 21-day return. This is a
    ground-truth generator for mechanism tests ONLY -- every item is labeled
    source='synthetic' and titled 'SYNTHETIC ...'. Never present synthetic
    events as real market news.
    """
    rng = np.random.default_rng(seed)
    tickers = [str(t) for t in pi.tickers]
    if asset_returns is not None and len(asset_returns):
        start = asset_returns.index.min() if start is None else pd.Timestamp(start)
        end = asset_returns.index.max() if end is None else pd.Timestamp(end)
    else:
        start = pd.Timestamp(start) if start is not None else pd.Timestamp("2015-01-01")
        end = pd.Timestamp(end) if end is not None else pd.Timestamp("2024-12-31")
    n_days = max(int((end - start).days), 1)
    if n_events is None:
        n_events = max(int(n_days * 0.05), 5)   # ~1 event per 20 days

    items: List[NewsItem] = []
    for k in range(n_events):
        day = start + pd.Timedelta(days=int(rng.integers(0, n_days + 1)))
        mag = float(rng.uniform(0.3, 1.0))
        if rng.random() < 0.3:
            sign = float(rng.choice([-1.0, 1.0]))
            items.append(NewsItem(
                source="synthetic",
                title=f"SYNTHETIC macro event ({'positive' if sign > 0 else 'negative'})",
                url=f"synthetic://seed{seed}/{k}",
                published=day, tickers=[], score=sign * mag,
                matched=["synthetic"], level="market"))
            continue
        t = tickers[int(rng.integers(0, len(tickers)))]
        sign = float(rng.choice([-1.0, 1.0]))
        if (asset_returns is not None and t in asset_returns.columns
                and rng.random() < informative_prob):
            fut = asset_returns[t].loc[day:]
            if len(fut) >= 5:
                fwd = float(fut.iloc[:21].sum())
                if abs(fwd) > 1e-9:
                    sign = 1.0 if fwd > 0 else -1.0
        items.append(NewsItem(
            source="synthetic",
            title=(f"SYNTHETIC {'positive' if sign > 0 else 'negative'} "
                   f"event for {t}"),
            url=f"synthetic://seed{seed}/{k}",
            published=day, tickers=[t], score=sign * mag,
            matched=["synthetic"], level="idiosyncratic"))
    items.sort(key=lambda i: (i.published is None, i.published))
    return items


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------
def render_intel_report(meta: Dict, items: List[NewsItem],
                        views: pd.DataFrame, views_prov: Dict,
                        earnings: List[Dict],
                        failures: List[str]) -> str:
    L: List[str] = []
    L.append("# Market Intelligence Report")
    L.append("")
    L.append(f"- Mode: **{meta.get('mode', 'unspecified')}**  ·  generated "
             f"{meta.get('generated_at', '')}")
    L.append(f"- Universe: {len(meta.get('tickers', []))} assets · "
             f"factors: {', '.join(meta.get('factors', [])) or '-'}")
    L.append(f"- Items collected: {len(items)}  ·  failures: {len(failures)}")
    if meta.get("mode") == "synthetic-demo":
        L.append("- **SYNTHETIC EVENTS — mechanism demonstration only, NOT "
                 "real market news.**")
    L.append("")
    if failures:
        L.append("## Collector failures (graceful, never fabricated around)")
        for f in failures:
            L.append(f"- `{f}`")
        L.append("")
    fed = [i for i in items if i.source == "fed"]
    if fed:
        L.append("## Federal Reserve press items (latest 5)")
        for i in sorted(fed, key=lambda x: (x.published is None, x.published),
                        reverse=True)[:5]:
            d = i.published.strftime("%Y-%m-%d") if i.published is not None else "?"
            L.append(f"- {d} · score {i.score:+.2f} · {i.title[:100]}")
        L.append("")
    if earnings:
        L.append("## Earnings within horizon (news tilts suppressed)")
        for f in earnings:
            L.append(f"- {f['ticker']}: {f['earnings_date']} "
                     f"({f['days_until']} days)")
        L.append("")
    L.append("## Proposed bounded views (mu adjustments)")
    L.append("")
    L.append(f"Rule: `mu_adj = clip(scale·trust·(idio + mkt_avg·beta_rel), "
             f"±{views_prov.get('max_adj')})`, half-life "
             f"{views_prov.get('half_life_days')}d, scale "
             f"{views_prov.get('scale')}; items used "
             f"{views_prov.get('n_items_used')}/{views_prov.get('n_items_available')}"
             f" (point-in-time as of {views_prov.get('as_of')}).")
    L.append("")
    if views is None or views.empty:
        L.append("_No tilt proposed: no usable point-in-time items._")
    else:
        cols = ["ticker", "mu_adjustment", "trust", "beta_rel", "reason"]
        show = views[[c for c in cols if c in views.columns]].copy()
        show["mu_adjustment"] = show["mu_adjustment"].map(
            lambda v: f"{v:+.4f}")
        header = "| " + " | ".join(show.columns) + " |"
        L.append(header)
        L.append("|" + "|".join(["---"] * len(show.columns)) + "|")
        for _, row in show.iterrows():
            L.append("| " + " | ".join(str(v) for v in row.tolist()) + " |")
    L.append("")
    L.append("---")
    L.append("*Heuristic lexicon scores; bounded, decayed, risk-shrunk. Not "
             "investment advice. Earnings transcripts are out of scope (no "
             "lawful key-free source) — dates/headlines only. Real-news "
             "history accumulates via the snapshot cache; synthetic items "
             "are labeled and for mechanism tests only.*")
    return "\n".join(L)
