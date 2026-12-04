"""
LAYER 2 - Live operational checks (rules-based, completely separate from the ML models).

  * FAA NAS Status feed  : airport closures, ground stops, ground delay programs,
                           arrival/departure delays      (official XML feed, no API key)
  * NAS Status web page  : active en-route events and ATCSCC announcements (page text)
  * Regional rule        : a region is "disrupted" when >= 2 of its mapped airports have a
                           qualifying active FAA event
  * Severe weather       : NWS active alerts (api.weather.gov) + Open-Meteo forecast hazards
  * Model weather        : forecast inputs for the Layer 1 models (Open-Meteo Previous Runs)

IMPORTANT: no FAA event is NOT proof of normal operations. Every function returns an
`ok` flag and a retrieval time so the app can say "could not check" instead of "all clear".
"""

from __future__ import annotations

import html as htmllib
import os
import re
import xml.etree.ElementTree as ET
import time
from datetime import datetime, timedelta, timezone

import numpy as np

import flight_common as fc

try:
    import requests
except ImportError:          # the app shows a clear message if requests is missing
    requests = None

# ----------------------------------------------------------------------------------
# Sources shown to the user
# ----------------------------------------------------------------------------------
SOURCES = {
    "FAA NAS Status (airport events)": "https://nasstatus.faa.gov/api/airport-status-information",
    "FAA NAS Status (website: airports, en-route events, ATCSCC announcements)": "https://nasstatus.faa.gov/",
    "FAA ATCSCC advisories database": "https://www.fly.faa.gov/adv/advAdvisoryForm.jsp",
    "NWS active alerts": "https://api.weather.gov/alerts/active",
    "National Hurricane Center": "https://www.nhc.noaa.gov/",
    "Open-Meteo forecast (hazards)": "https://api.open-meteo.com/v1/forecast",
    "Open-Meteo previous runs (model inputs)": "https://previous-runs-api.open-meteo.com/v1/forecast",
}
FAA_XML_URL = SOURCES["FAA NAS Status (airport events)"]
NAS_PAGE_URL = "https://nasstatus.faa.gov/list"
NWS_URL = "https://api.weather.gov/alerts/active"
OPEN_METEO_FORECAST = "https://api.open-meteo.com/v1/forecast"
OPEN_METEO_PREV = "https://previous-runs-api.open-meteo.com/v1/forecast"
CONTACT = os.environ.get("FLIGHT_APP_CONTACT", "student-project@example.edu")   # NWS asks for a contact
HEADERS = {"User-Agent": f"DATS6202-flight-risk-student-project ({CONTACT})"}

# ----------------------------------------------------------------------------------
# Rule settings (documented, change here)
# ----------------------------------------------------------------------------------
QUALIFYING_FAA_TYPES = {"AIRPORT_CLOSURE", "GROUND_STOP", "GROUND_DELAY", "ARRIVAL_DEPARTURE_DELAY"}
REGION_MIN_AIRPORTS = 2          # >= 2 mapped airports in the flight's region with a qualifying event
NATIONAL_MIN_AIRPORTS = 10       # >= 10 of the 25 mapped airports with a ground stop or closure
HAZARD_WINDOW_HOURS = 3          # look +/- 3 h around departure (origin) and arrival (destination)
GUST_KMH = 56                    # about 30 knots
SNOW_CM_PER_H = 2.0              # heavy snowfall rate
RAIN_MM_PER_H = 7.6              # heavy rain rate
VISIBILITY_M = 1600              # about 1 mile
THUNDER_CODES = {95, 96, 99}     # WMO weather codes: thunderstorm (with/without hail)


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def iso(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")


def _get(url: str, params: dict | None = None, accept: str | None = None,
         timeout: int = 20, retries: int = 3):
    if requests is None:
        raise RuntimeError("The 'requests' package is not installed (pip install requests)")
    headers = dict(HEADERS)
    if accept:
        headers["Accept"] = accept
    last_exc = None
    for attempt in range(retries):
        try:
            r = requests.get(url, params=params, headers=headers, timeout=timeout)
            if r.status_code in (429, 500, 502, 503, 504) and attempt < retries - 1:
                time.sleep(1.5 * (attempt + 1))
                continue
            r.raise_for_status()
            return r
        except Exception as exc:
            last_exc = exc
            if attempt < retries - 1:
                time.sleep(1.5 * (attempt + 1))
    raise last_exc


# ==================================================================================
# 1) FAA NAS Status - airport events (official XML feed)
# ==================================================================================
def classify_delay_type(name: str) -> str:
    n = name.lower()
    if "closure" in n:
        return "AIRPORT_CLOSURE"
    if "ground stop" in n:
        return "GROUND_STOP"
    if "ground delay" in n:
        return "GROUND_DELAY"
    if "deic" in n:
        return "DEICING"
    if "airspace" in n or "flow" in n:
        return "AIRSPACE_FLOW"
    if "delay" in n:
        return "ARRIVAL_DEPARTURE_DELAY"
    return "OTHER"


def _flatten(el, prefix=""):
    out = {}
    for k, v in el.attrib.items():
        out[f"{prefix}{k}"] = v
    for child in el:
        if len(child) or child.attrib:
            out.update(_flatten(child, f"{child.tag}."))
        txt = (child.text or "").strip()
        if txt:
            out[f"{prefix}{child.tag}"] = txt
    return out


def parse_airport_status_xml(xml_text: str) -> dict:
    """Pure parser (unit-testable). Collects every element that has an ARPT child."""
    root = ET.fromstring(xml_text)
    events = []
    for dt in root.iter("Delay_type"):
        name = (dt.findtext("Name") or "").strip()
        etype = classify_delay_type(name)
        for el in dt.iter():
            arpt = el.find("ARPT")
            if arpt is None or not (arpt.text or "").strip():
                continue
            fields = {k: v for k, v in _flatten(el).items() if k != "ARPT"}
            events.append({"airport": arpt.text.strip().upper(), "type": etype, "program": name,
                           "reason": fields.get("Reason", ""),
                           "detail": "; ".join(f"{k}: {v}" for k, v in fields.items())})
    return {"feed_update_time": (root.findtext("Update_Time") or "").strip(), "events": events}


def fetch_faa_airport_status() -> dict:
    try:
        parsed = parse_airport_status_xml(_get(FAA_XML_URL, accept="application/xml").text)
        return {"ok": True, "retrieved_utc": iso(utc_now()), "source": FAA_XML_URL, "error": "", **parsed}
    except Exception as exc:                                    # network, XML, anything
        return {"ok": False, "retrieved_utc": iso(utc_now()), "source": FAA_XML_URL,
                "feed_update_time": "", "events": [], "error": f"{type(exc).__name__}: {exc}"}


# ==================================================================================
# 2) NAS Status page - en-route events and ATCSCC announcements (best effort)
# ==================================================================================
_EN_ROUTE = "active en route events"
_FORECAST = "forecast events"
_ATCSCC = "air traffic control system command center (atcscc) announcements"


def parse_nas_page_text(page_html: str) -> dict:
    """Pure parser. Returns 'unavailable' (NOT 'none') when the expected headings are missing,
    e.g. when the page is built by JavaScript and the raw HTML has no event text."""
    text = re.sub(r"(?is)<(script|style).*?</\1>", " ", page_html)
    text = htmllib.unescape(re.sub(r"<[^>]+>", "\n", text))
    lines = [re.sub(r"\s+", " ", ln).strip() for ln in text.splitlines() if ln.strip()]
    low = [ln.lower() for ln in lines]

    def find(marker, start=0):
        for i in range(start, len(low)):
            if marker in low[i]:
                return i
        return None

    def section(start_marker, end_markers):
        i = find(start_marker)
        if i is None:
            return {"status": "unavailable", "lines": []}
        ends = [j for j in (find(m, i + 1) for m in end_markers) if j is not None]
        body = lines[i + 1:(min(ends) if ends else min(len(lines), i + 31))]
        body = body[:30]
        if any(b.lower().startswith("no ") for b in body[:2]) and len(body) <= 2:
            return {"status": "none_reported", "lines": body}
        return {"status": "events", "lines": body} if body else {"status": "none_reported", "lines": []}

    return {"en_route": section(_EN_ROUTE, [_FORECAST, _ATCSCC]),
            "atcscc": section(_ATCSCC, ["privacy", "feedback"])}


def fetch_nas_page_sections() -> dict:
    last_exc = None
    for url in (NAS_PAGE_URL, "https://nasstatus.faa.gov/"):
        try:
            parsed = parse_nas_page_text(_get(url, accept="text/html").text)
            ok = parsed["en_route"]["status"] != "unavailable" or parsed["atcscc"]["status"] != "unavailable"
            if ok:
                return {"ok": True, "retrieved_utc": iso(utc_now()), "source": url, "error": "", **parsed}
            last_exc = RuntimeError("Could not read these sections from the page automatically")
        except Exception as exc:
            last_exc = exc
    un = {"status": "unavailable", "lines": []}
    return {"ok": False, "retrieved_utc": iso(utc_now()), "source": NAS_PAGE_URL,
            "error": f"{type(last_exc).__name__}: {last_exc}", "en_route": un, "atcscc": dict(un)}


# ==================================================================================
# 3) Region rule and flight-level summary (pure function)
# ==================================================================================
def evaluate_faa(faa: dict, origin: str, dest: str) -> dict:
    """Apply the documented rules to the parsed FAA events."""
    qualifying = [e for e in faa.get("events", []) if e["type"] in QUALIFYING_FAA_TYPES]
    by_airport: dict[str, list] = {}
    for e in qualifying:
        by_airport.setdefault(e["airport"], []).append(e)

    def region_info(airport):
        region = fc.REGION_OF.get(airport)
        members = fc.REGIONS.get(region, [])
        hit = sorted(a for a in members if a in by_airport)
        return {"airport": airport, "region": region, "airports_with_events": hit,
                "count": len(hit), "regional_disruption": len(hit) >= REGION_MIN_AIRPORTS}

    regions = {}
    for ap in (origin, dest):
        info = region_info(ap)
        regions[info["region"]] = info                 # one entry per distinct region
    severe = [a for a in fc.AIRPORTS if any(e["type"] in ("GROUND_STOP", "AIRPORT_CLOSURE")
                                            for e in by_airport.get(a, []))]
    return {
        "feed_ok": faa.get("ok", False),
        "origin_events": by_airport.get(origin, []),
        "dest_events": by_airport.get(dest, []),
        "regions": list(regions.values()),
        "regional_disruption": any(r["regional_disruption"] for r in regions.values()),
        "national_disruption": len(severe) >= NATIONAL_MIN_AIRPORTS,
        "severe_airports": severe,
        "total_qualifying_events": len(qualifying),
        "event_present": bool(by_airport.get(origin) or by_airport.get(dest)
                              or any(r["regional_disruption"] for r in regions.values())
                              or len(severe) >= NATIONAL_MIN_AIRPORTS),
    }


# ==================================================================================
# 4) Severe weather: NWS alerts at the airport
# ==================================================================================
NWS_CATEGORIES = [
    ("Hurricane / tropical storm", ["hurricane", "tropical storm", "storm surge", "typhoon"]),
    ("Blizzard / winter storm / heavy snow", ["blizzard", "winter storm", "ice storm", "heavy snow",
                                              "snow squall", "lake effect snow", "winter weather",
                                              "freezing rain"]),
    ("Severe thunderstorm / tornado", ["severe thunderstorm", "tornado"]),
    ("Strong wind", ["high wind", "extreme wind", "wind advisory"]),
    ("Flooding", ["flash flood", "flood warning"]),
    ("Low visibility", ["dense fog", "dense smoke", "blowing dust", "dust storm"]),
]


def _parse_time(s):
    if not s:
        return None
    try:
        return datetime.fromisoformat(s.replace("Z", "+00:00"))
    except ValueError:
        return None


def parse_nws_alerts(geojson: dict, window_start: datetime, window_end: datetime) -> list[dict]:
    """Pure parser. Keeps flight-relevant alerts and marks whether they overlap the flight window."""
    out = []
    for feat in geojson.get("features", []):
        p = feat.get("properties", {})
        event = p.get("event", "")
        low = event.lower()
        if "wind chill" in low:
            continue
        category = next((cat for cat, keys in NWS_CATEGORIES if any(k in low for k in keys)), None)
        if category is None:
            continue
        start = _parse_time(p.get("onset") or p.get("effective") or p.get("sent"))
        end = _parse_time(p.get("ends") or p.get("expires"))
        if start and end:
            overlaps = start <= window_end and end >= window_start
            timing = "overlaps the flight window" if overlaps else "active but not during the flight window"
        else:
            overlaps, timing = None, "timing not given"
        out.append({"event": event, "category": category, "severity": p.get("severity", ""),
                    "headline": p.get("headline", ""), "area": p.get("areaDesc", ""),
                    "start": iso(start) if start else "", "end": iso(end) if end else "",
                    "timing": timing, "overlaps": overlaps, "link": feat.get("id", "")})
    return out


def fetch_nws_alerts(airport: str, window_start: datetime, window_end: datetime) -> dict:
    lat, lon = fc.AIRPORTS[airport][2], fc.AIRPORTS[airport][3]
    url = NWS_URL
    try:
        gj = _get(url, params={"point": f"{lat:.4f},{lon:.4f}"}, accept="application/geo+json").json()
        return {"ok": True, "airport": airport, "retrieved_utc": iso(utc_now()), "source": url,
                "alerts": parse_nws_alerts(gj, window_start, window_end), "error": ""}
    except Exception as exc:
        return {"ok": False, "airport": airport, "retrieved_utc": iso(utc_now()), "source": url,
                "alerts": [], "error": f"{type(exc).__name__}: {exc}"}


# ==================================================================================
# 5) Severe weather: forecast hazards (Open-Meteo) around the flight hour
# ==================================================================================
def parse_hazards(js: dict, when_utc: datetime) -> list[dict]:
    h = js["hourly"]
    times = [datetime.fromisoformat(t).replace(tzinfo=timezone.utc) for t in h["time"]]
    lo, hi = when_utc - timedelta(hours=HAZARD_WINDOW_HOURS), when_utc + timedelta(hours=HAZARD_WINDOW_HOURS)
    idx = [i for i, t in enumerate(times) if lo <= t <= hi]

    def peak(name, fn=max):
        vals = [h[name][i] for i in idx if h.get(name) and h[name][i] is not None]
        return fn(vals) if vals else None

    flags = []
    gust = peak("wind_gusts_10m")
    if gust is not None and gust >= GUST_KMH:
        flags.append({"hazard": "Strong wind gusts", "value": f"{gust:.0f} km/h", "rule": f">= {GUST_KMH} km/h"})
    snow = peak("snowfall")
    if snow is not None and snow >= SNOW_CM_PER_H:
        flags.append({"hazard": "Heavy snowfall", "value": f"{snow:.1f} cm/h", "rule": f">= {SNOW_CM_PER_H} cm/h"})
    rain = peak("precipitation")
    if rain is not None and rain >= RAIN_MM_PER_H and not (snow and snow > 0):
        flags.append({"hazard": "Heavy rain", "value": f"{rain:.1f} mm/h", "rule": f">= {RAIN_MM_PER_H} mm/h"})
    codes = [h["weather_code"][i] for i in idx if h.get("weather_code") and h["weather_code"][i] is not None]
    if any(int(c) in THUNDER_CODES for c in codes):
        flags.append({"hazard": "Thunderstorms forecast", "value": "weather code 95-99", "rule": "WMO thunderstorm codes"})
    vis = peak("visibility", min)
    if vis is not None and vis <= VISIBILITY_M:
        flags.append({"hazard": "Low visibility", "value": f"{vis:.0f} m", "rule": f"<= {VISIBILITY_M} m"})
    return flags


def fetch_forecast_hazards(airport: str, when_utc: datetime) -> dict:
    lat, lon = fc.AIRPORTS[airport][2], fc.AIRPORTS[airport][3]
    params = {"latitude": lat, "longitude": lon, "timezone": "GMT", "forecast_days": 16, "past_days": 2,
              "hourly": "wind_gusts_10m,snowfall,precipitation,weather_code,visibility"}
    try:
        js = _get(OPEN_METEO_FORECAST, params=params).json()
        return {"ok": True, "airport": airport, "retrieved_utc": iso(utc_now()), "source": OPEN_METEO_FORECAST,
                "flags": parse_hazards(js, when_utc), "error": ""}
    except Exception as exc:
        return {"ok": False, "airport": airport, "retrieved_utc": iso(utc_now()), "source": OPEN_METEO_FORECAST,
                "flags": [], "error": f"{type(exc).__name__}: {exc}"}


# ==================================================================================
# 6) Weather INPUTS for the Layer 1 models (same definition as the training columns)
# ==================================================================================
def extract_model_weather(js: dict, hour_utc: datetime, side: str) -> tuple[dict, str]:
    """Pick the forecast values for one UTC hour. Uses the 'previous_day2' forecast (the same
    thing the models were trained on); if it is not available yet (flight is more than about
    48 h away) falls back to the latest forecast and says so."""
    h = js["hourly"]
    key = hour_utc.strftime("%Y-%m-%dT%H:00")
    if key not in h["time"]:
        return {}, "unavailable"
    i = h["time"].index(key)
    feats, used_fallback = {}, False
    for v in fc.WX_VARS:
        val = h.get(f"{v}_previous_day2", [None] * len(h["time"]))[i]
        if val is None:
            val = h.get(f"{v}_previous_day0", [None] * len(h["time"]))[i]
            used_fallback = used_fallback or val is not None
        feats[f"{side}_{v}_previous_day2"] = np.nan if val is None else float(val)
    if all(np.isnan(x) for x in feats.values()):
        return feats, "unavailable"
    return feats, ("latest forecast (lead time longer than the 48 h the model was trained on)"
                   if used_fallback else "forecast issued about 48 h before (matches training)")


def fetch_model_weather(origin: str, dest: str, dep_utc: datetime, arr_utc: datetime) -> dict:
    """Origin weather at the scheduled departure hour, destination weather at the scheduled
    arrival hour (both floored to the hour, exactly like the training data)."""
    feats, notes, err = {}, {}, ""
    try:
        for side, ap, when in (("origin", origin, dep_utc), ("dest", dest, arr_utc)):
            lat, lon = fc.AIRPORTS[ap][2], fc.AIRPORTS[ap][3]
            hourly = ",".join(f"{v}_previous_day{d}" for v in fc.WX_VARS for d in (0, 2))
            js = _get(OPEN_METEO_PREV, params={"latitude": lat, "longitude": lon, "hourly": hourly,
                                               "past_days": 7, "forecast_days": 16, "timezone": "GMT"}).json()
            f, note = extract_model_weather(js, when.replace(minute=0, second=0, microsecond=0), side)
            feats.update(f)
            notes[side] = note
        ok = all(n != "unavailable" for n in notes.values())
    except Exception as exc:
        ok, err = False, f"{type(exc).__name__}: {exc}"
    return {"ok": ok, "retrieved_utc": iso(utc_now()), "source": OPEN_METEO_PREV,
            "features": feats, "notes": notes, "error": err}
