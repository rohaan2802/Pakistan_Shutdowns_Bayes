"""Data loading and preprocessing for the Pakistan internet-shutdown project.

Steps (same for every series):
1. read the raw IODA JSON (data/raw) exactly as downloaded,
2. turn the value list into a UTC-indexed pandas Series (None -> NaN),
3. aggregate to hourly resolution:
     * ping-slash24 (10-min steps): hourly MEDIAN, which removes the one-off
       single-sample measurement glitches that IODA's active probing sometimes has;
     * gtr (Google traffic, 30-min steps): hourly mean;
     * merit-nt / bgp (5-min steps): hourly mean (only used for exploration).
4. keep missing hours as NaN (models simply skip them, nothing is imputed).
"""
import json, pathlib
import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"
PKT = pd.Timedelta(hours=5)  # Pakistan Standard Time = UTC+5 (no daylight saving)

ENTITIES = ["Pakistan", "Punjab", "Sindh", "Balochistan", "KP", "Islamabad"]
PROVINCES = ["Punjab", "Sindh", "Balochistan", "KP", "Islamabad"]  # Islamabad = Islamabad Capital Territory
SIGNALS = ["gtr", "merit-nt", "ping-slash24", "bgp"]

# Shutdown events studied. Times are UTC and come from the cited reports (not from our data).
EVENTS = pd.DataFrame([
    dict(event="E1", window="2023-05_imran_khan_arrest",
         label="May 2023 nationwide mobile shutdown (Imran Khan arrest)",
         start="2023-05-09 13:00", end="2023-05-12 17:00",
         scope="Nationwide mobile data",
         entities="Pakistan;Punjab;Sindh;Balochistan;KP;Islamabad",
         source="ISOC Pulse https://pulse.internetsociety.org/en/shutdowns/internet-suspended-in-azad-kashmir-federal-capital-territory-punjab-sindh-pakistan-9-may-2023/ ; "
                "Cloudflare https://blog.cloudflare.com/q2-2023-internet-disruption-summary/ (mobile ASNs down from 13:00 UTC 9 May (Jazz), restored 17:00 UTC 12 May)"),
    dict(event="E2", window="2024-02_election_day",
         label="8 Feb 2024 general-election-day mobile shutdown",
         start="2024-02-08 02:00", end="2024-02-08 15:00",
         scope="Nationwide mobile data and voice",
         entities="Pakistan;Punjab;Sindh;Balochistan;KP;Islamabad",
         source="ISOC Pulse https://pulse.internetsociety.org/en/shutdowns/internet-suspended-in-pakistan-8-february-2024/ (02:00-15:00 UTC, 13 h)"),
    dict(event="E3", window="2024-11_pti_protest",
         label="Nov 2024 PTI protest shutdown (Islamabad/Rawalpindi + parts of KP/Punjab)",
         start="2024-11-22 19:00", end="2024-11-27 02:00",
         scope="Regional mobile data (Islamabad, parts of Punjab and KP)",
         entities="Pakistan;Islamabad;Punjab;KP",
         source="Dawn https://www.dawn.com/news/1874297 (suspension from 23 Nov) ; Dawn https://www.dawn.com/news/1875102 (restored 07:00 PKT 27 Nov) ; "
                "Amnesty https://www.amnesty.org/en/latest/news/2024/11/urgent-and-transparent-investigation-needed-into-deadly-crackdown-on-opposition-protesters/"),
    dict(event="E4", window="2025-08_balochistan",
         label="Aug 2025 province-wide Balochistan mobile data suspension",
         start="2025-08-05 16:00", end="2025-08-21 12:00",
         scope="Province-wide 3G/4G in Balochistan",
         entities="Balochistan;Pakistan",
         source="ISOC Pulse https://pulse.internetsociety.org/en/shutdowns/internet-suspended-in-balochistan-pakistan-5-august-2025/ (start 16:00 UTC 5 Aug) ; "
                "Dawn https://www.dawn.com/news/1932301/ (restoration on BHC order 21 Aug 2025; end hour approximate)"),
])
EVENTS["start"] = pd.to_datetime(EVENTS["start"])
EVENTS["end"] = pd.to_datetime(EVENTS["end"])
EVENTS["duration_h"] = (EVENTS["end"] - EVENTS["start"]).dt.total_seconds() / 3600


def load_raw(window, entity, signal):
    """Return the raw IODA series (UTC index) or None if IODA has no data for it."""
    f = RAW / f"{window}__{entity}__{signal}.json"
    if not f.exists():
        return None
    data = json.loads(f.read_text())["data"][0]
    if not data:
        return None
    s = data[0]
    vals = np.array([np.nan if v is None else v for v in s["values"]], dtype=float)
    idx = pd.to_datetime(s["from"] + np.arange(len(vals)) * s["step"], unit="s")
    return pd.Series(vals, idx, name=f"{entity}|{signal}")


def load_raw_extra(window, entity, signal):
    """Raw IODA series for the extra datasources fetched for the E4 check (ping-slash24-loss,
    ping-slash24-latency, mozilla, regional gtr). Their values are nested dicts such as
    [{"agg_values": {"loss_pct": 31.7, "probe_count": 205}}]; we keep the main value (not the counts).
    Returns None if IODA has no data for the series."""
    f = RAW / f"{window}__{entity}__{signal}.json"
    if not f.exists():
        return None
    data = json.loads(f.read_text())["data"][0]
    if not data:
        return None
    s = data[0]

    def val(v):
        if isinstance(v, list):
            if not v:
                return np.nan
            a = v[0].get("agg_values", {})
            keys = [k for k in a if k not in ("probe_count", "city_count")]
            return np.nan if not keys or a[keys[0]] is None else a[keys[0]]
        return np.nan if v is None else v

    vals = np.array([val(v) for v in s["values"]], dtype=float)
    if np.isnan(vals).all():
        return None
    idx = pd.to_datetime(s["from"] + np.arange(len(vals)) * s["step"], unit="s")
    return pd.Series(vals, idx, name=f"{entity}|{signal}")


def to_hourly(s, signal):
    """Aggregate to 1-hour bins (median for ping-slash24, mean otherwise)."""
    r = s.resample("1h")
    h = r.median() if signal == "ping-slash24" else r.mean()
    # an hour with fewer than half of its samples present is treated as missing
    n_expected = int(3600 / pd.Series(s.index).diff().dt.total_seconds().median())
    cnt = r.count()
    h[cnt < max(1, n_expected // 2)] = np.nan
    return h


def build_processed():
    """Create one tidy hourly CSV per study window in data/processed/."""
    PROC.mkdir(parents=True, exist_ok=True)
    for w in EVENTS["window"]:
        cols = {}
        for e in ENTITIES:
            for sig in SIGNALS:
                s = load_raw(w, e, sig)
                if s is not None:
                    cols[f"{e}|{sig}"] = to_hourly(s, sig)
        df = pd.DataFrame(cols)
        df.index.name = "time_utc"
        df.to_csv(PROC / f"hourly_{w}.csv")
    EVENTS.to_csv(PROC / "events.csv", index=False)


def load_hourly(window):
    return pd.read_csv(PROC / f"hourly_{window}.csv", index_col=0, parse_dates=True)


if __name__ == "__main__":
    build_processed()
