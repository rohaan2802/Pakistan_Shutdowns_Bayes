"""Download raw IODA signals for Pakistan (country + provinces) around the studied shutdown events.

IODA = Internet Outage Detection and Analysis (Georgia Tech). Public API, no key needed.
Raw JSON responses are saved unchanged in data/raw/ so every later step can be re-run offline.

Usage:  python src/download_ioda.py
"""
import json, time, pathlib, datetime as dt
import requests

API = "https://api.ioda.inetintel.cc.gatech.edu/v2"
ROOT = pathlib.Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
RAW.mkdir(parents=True, exist_ok=True)

# entity name -> (entityType, code). Province region ids are IODA's own ids.
ENTITIES = {
    "Pakistan": ("country", "PK"),
    "Punjab": ("region", "3087"),
    "Sindh": ("region", "3088"),
    "Balochistan": ("region", "3082"),
    "KP": ("region", "3089"),          # Khyber Pakhtunkhwa
    "Islamabad": ("region", "3084"),
}

# Download windows (UTC). Each window covers ~3 weeks of normal data before the event and ~1 week after.
WINDOWS = {
    "2023-05_imran_khan_arrest": ("2023-04-18", "2023-05-26"),
    "2024-02_election_day":      ("2024-01-15", "2024-02-20"),
    "2024-11_pti_protest":       ("2024-11-01", "2024-12-06"),
    "2025-08_balochistan":       ("2025-07-10", "2025-09-15"),
}
DATASOURCES = ["gtr", "merit-nt", "ping-slash24", "bgp"]


def ts(day):
    return int(dt.datetime.strptime(day, "%Y-%m-%d").replace(tzinfo=dt.timezone.utc).timestamp())


def get(url, params, tries=4):
    for k in range(tries):
        try:
            r = requests.get(url, params=params, timeout=120)
            r.raise_for_status()
            return r.json()
        except Exception as e:  # network hiccup -> retry with backoff
            print("  retry", k, e)
            time.sleep(3 * (k + 1))
    raise RuntimeError(url)


def main():
    for wname, (a, b) in WINDOWS.items():
        for ename, (etype, code) in ENTITIES.items():
            for ds in DATASOURCES:
                if etype == "region" and ds == "gtr":
                    continue  # Google traffic is only published at country level
                out = RAW / f"{wname}__{ename}__{ds}.json"
                if out.exists():
                    continue
                url = f"{API}/signals/raw/{etype}/{code}"
                js = get(url, {"from": ts(a), "until": ts(b), "datasource": ds})
                out.write_text(json.dumps(js))
                print("saved", out.name)
    # IODA's own automatic outage events for Pakistan (used to cross-check HMM detections)
    out = RAW / "ioda_outage_events_PK_2023_2025.json"
    if not out.exists():
        js = get(f"{API}/outages/events", {"entityType": "country", "entityCode": "PK",
                                           "from": ts("2023-01-01"), "until": ts("2025-12-01"), "limit": 500})
        out.write_text(json.dumps(js))
    for ename, (etype, code) in ENTITIES.items():
        if etype != "region":
            continue
        out = RAW / f"ioda_outage_events_{ename}_2023_2025.json"
        if not out.exists():
            js = get(f"{API}/outages/events", {"entityType": "region", "entityCode": code,
                                               "from": ts("2023-01-01"), "until": ts("2025-12-01"), "limit": 500})
            out.write_text(json.dumps(js))
    # Extra datasources for Balochistan during E4 (Aug 2025), fetched to check whether any other IODA signal
    # can see the province-wide mobile data suspension (ping-slash24 shows almost no change).
    a, b = WINDOWS["2025-08_balochistan"]
    for ds in ["gtr", "ping-slash24-loss", "ping-slash24-latency", "mozilla"]:
        out = RAW / f"2025-08_balochistan__Balochistan__{ds}.json"
        if not out.exists():
            js = get(f"{API}/signals/raw/region/3082", {"from": ts(a), "until": ts(b), "datasource": ds})
            out.write_text(json.dumps(js))
            print("saved", out.name)
            time.sleep(3)


if __name__ == "__main__":
    main()
