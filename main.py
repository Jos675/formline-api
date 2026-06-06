"""
FORMLINE data backend — two-provider race-card aggregator + reconciler.

Pulls today's meetings/races/runners from two sources, normalises them to one
schema, and serves clean JSON to the FORMLINE front end.

  Providers:
    - oddspro      (AU racing + bookmaker odds, free dev access)
    - theracingapi (UK/IRE/HK + global; AU only with paid add-on)

  Public endpoints (all return JSON):
    GET /health
    GET /meetings?date=YYYY-MM-DD            -> list of unified meetings
    GET /races?date=&track=                  -> races for one meeting
    GET /runners?date=&track=&race=          -> unified runners for one race
    GET /debug/raw?provider=oddspro|racingapi&date=   -> raw upstream JSON

  Set your keys as environment variables (never hard-code them):
    ODDSPRO_KEY          (if oddspro requires a key/header — see notes)
    RACING_API_USER
    RACING_API_PASS

Run locally:
    pip install -r requirements.txt
    uvicorn main:app --reload
    open http://127.0.0.1:8000/health
"""

import os
import re
import time
import datetime as dt
from typing import Any

import httpx
from fastapi import FastAPI, Query
from fastapi.middleware.cors import CORSMiddleware

try:
    from zoneinfo import ZoneInfo
    AU_TZ = ZoneInfo("Australia/Sydney")
except Exception:                      # pragma: no cover
    AU_TZ = None

# ---------------------------------------------------------------------------
# config
# ---------------------------------------------------------------------------
ODDSPRO_BASE = os.getenv("ODDSPRO_BASE", "https://oddspro.com.au")
ODDSPRO_KEY = os.getenv("ODDSPRO_KEY", "")          # only if required
RACING_API_BASE = "https://api.theracingapi.com"
RACING_API_USER = os.getenv("RACING_API_USER", "")
RACING_API_PASS = os.getenv("RACING_API_PASS", "")

# which origins may call this backend from the browser.
# replace "*" with your real Pages URL once it works, e.g.
#   ALLOW_ORIGINS=https://jos675.github.io
ALLOW_ORIGINS = os.getenv("ALLOW_ORIGINS", "*").split(",")

CACHE_TTL = 120          # seconds; avoids hammering the providers
_cache: dict[str, tuple[float, Any]] = {}

app = FastAPI(title="FORMLINE Data Backend", version="1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOW_ORIGINS,
    allow_methods=["GET"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def today_au() -> str:
    now = dt.datetime.now(AU_TZ) if AU_TZ else dt.datetime.utcnow()
    return now.strftime("%Y-%m-%d")


def norm(s: Any) -> str:
    """Normalise a name for matching: lowercase, strip country suffix & punctuation."""
    s = str(s or "").lower().strip()
    s = re.sub(r"\([a-z]{2,4}\)", "", s)           # drop "(nz)", "(gb)" etc.
    s = re.sub(r"[^a-z0-9 ]", "", s)
    return re.sub(r"\s+", " ", s).strip()


def fnum(v: Any) -> float | None:
    try:
        return float(str(v).replace("kg", "").strip())
    except (TypeError, ValueError):
        return None


def empty_runner(name: str) -> dict:
    return {
        "name": name, "barrier": None, "number": None, "weight": None,
        "jockey": "", "trainer": "", "age": None,
        "odds": None, "open_odds": None, "movement_pct": None,
        "sources": [], "conflicts": [],
    }


# ===========================================================================
# PROVIDER 1 — oddspro  (AU meeting list + market-movers feed for odds)
#   /api/external/meetings -> flat meeting list (confirmed)
#   /api/external/movers   -> runners that moved, with track/raceNumber/odds
#   Movers is a SUBSET (only horses whose price moved), so a race's field
#   may be partial. Structural fields (barrier/weight/jockey) aren't in movers.
# ===========================================================================
def _oddspro_headers() -> dict:
    h = {"Accept": "application/json"}
    if ODDSPRO_KEY:
        h["Authorization"] = f"Bearer {ODDSPRO_KEY}"        # adjust if their scheme differs
    cookie = os.getenv("ODDSPRO_COOKIE", "")
    if cookie:
        h["Cookie"] = cookie     # fallback: paste a logged-in session cookie if endpoints need it
    return h


async def fetch_oddspro_meetings_raw(client: httpx.AsyncClient, date: str) -> Any:
    url = f"{ODDSPRO_BASE}/api/external/meetings"
    r = await client.get(url, params={"type": "T", "date": date},
                         headers=_oddspro_headers(), timeout=20)
    r.raise_for_status()
    return r.json()


async def fetch_oddspro_movers_raw(client: httpx.AsyncClient, date: str) -> Any:
    # external movers feed; large limit so we get the whole day, thoroughbreds only
    url = f"{ODDSPRO_BASE}/api/external/movers"
    r = await client.get(url, params={"type": "T", "limit": 1000, "date": date},
                         headers=_oddspro_headers(), timeout=20)
    r.raise_for_status()
    return r.json()


def _movers_list(raw: Any) -> list[dict]:
    # endpoint may return a bare list or {"data":[...]}
    if isinstance(raw, list):
        return raw
    if isinstance(raw, dict):
        return raw.get("data") or []
    return []


def build_oddspro(meetings_raw: Any, movers_raw: Any) -> list[dict]:
    """
    Build meetings -> races -> runners.
    Track list comes from the meetings endpoint (so every AU meeting shows,
    even with no movers). Races/runners + odds come from the movers feed.
    Confirmed movers fields: runnerName, runnerNumber, track, raceNumber,
    currentBestOdds, firstPrice, bestMovementPercentage, meetingType.
    """
    # start with every domestic thoroughbred meeting (empty races for now)
    meetings: dict[str, dict] = {}
    for m in (meetings_raw.get("data") or []):
        name = m.get("meetingName") or ""
        if not name:
            continue
        meetings[norm(name)] = {
            "track": name,
            "region": m.get("domesticInternational") or "",
            "races": {},     # keyed by race number
        }

    # fill races/runners from movers (thoroughbred only)
    for mv in _movers_list(movers_raw):
        if (mv.get("meetingType") or "T") != "T":
            continue
        track = mv.get("track") or ""
        rno = mv.get("raceNumber")
        if not track or rno is None:
            continue
        mk = norm(track)
        mt = meetings.setdefault(mk, {"track": track,
                                      "region": mv.get("location") or "",
                                      "races": {}})
        rc = mt["races"].setdefault(rno, {"number": rno,
                                          "name": mv.get("raceName") or "",
                                          "distance": None,
                                          "runners": []})
        rc["runners"].append({
            "name": mv.get("runnerName") or "",
            "barrier": None,                       # not in movers; saddlecloth is runnerNumber
            "number": mv.get("runnerNumber"),
            "weight": None,
            "jockey": "",
            "trainer": "",
            "age": None,
            "odds": fnum(mv.get("currentBestOdds")),
            "open_odds": fnum(mv.get("firstPrice")),
            "movement_pct": mv.get("bestMovementPercentage"),
        })

    # collapse race dicts to sorted lists
    out = []
    for mt in meetings.values():
        races = sorted(mt["races"].values(),
                       key=lambda r: (r["number"] is None, r["number"]))
        out.append({"track": mt["track"], "region": mt["region"], "races": races})
    return out


# ===========================================================================
# PROVIDER 2 — The Racing API  (UK/IRE/HK + global; AU = paid add-on)
# ===========================================================================
async def fetch_racingapi_raw(client: httpx.AsyncClient, date: str) -> Any:
    if not (RACING_API_USER and RACING_API_PASS):
        return {"_skipped": "no RACING_API_USER / RACING_API_PASS set"}
    # free tier: /v1/racecards/free ; paid tiers: /v1/racecards
    url = f"{RACING_API_BASE}/v1/racecards/free"
    r = await client.get(
        url, params={"day": "today"},
        auth=(RACING_API_USER, RACING_API_PASS), timeout=20,
    )
    r.raise_for_status()
    return r.json()


def parse_racingapi(raw: Any) -> list[dict]:
    """
    >>> ADJUST to match real JSON (GET /debug/raw?provider=racingapi). <<<
    Typical shape: { "racecards": [ { "course":.., "race_name":.., "distance":..,
                       "runners":[ {"horse":..,"draw":..,"lbs":..,"jockey":..,
                                    "trainer":..,"age":..} ] } ] }
    """
    if not isinstance(raw, dict) or "racecards" not in raw:
        return []
    by_course: dict[str, dict] = {}
    for race in raw.get("racecards", []):
        course = race.get("course") or race.get("meeting") or ""
        m = by_course.setdefault(course, {"track": course,
                                           "region": race.get("region") or "INT",
                                           "races": []})
        runners = []
        for rn in (race.get("runners") or []):
            lbs = fnum(rn.get("lbs"))
            runners.append({
                "name": rn.get("horse") or rn.get("name") or "",
                "barrier": rn.get("draw"),
                "weight": round(lbs * 0.453592, 1) if lbs else None,   # lbs -> kg
                "jockey": rn.get("jockey") or "",
                "trainer": rn.get("trainer") or "",
                "age": rn.get("age"),
                "odds": None,                       # add odds mapping if your plan returns it
            })
        m["races"].append({
            "number": race.get("race_no") or race.get("number"),
            "name": race.get("race_name") or "",
            "distance": race.get("distance"),
            "runners": runners,
        })
    return list(by_course.values())


# ===========================================================================
# RECONCILIATION
# ===========================================================================
def reconcile(provider_meetings: list[tuple[str, list[dict]]]) -> list[dict]:
    """
    Merge meetings from all providers.
      key meeting by normalised track, race by race number, runner by horse name.
      structural fields (barrier/weight/jockey/trainer/age): first non-null wins,
      conflicts recorded; odds: prefer oddspro.
    """
    merged: dict[str, dict] = {}
    for prov_name, meetings in provider_meetings:
        for mtg in meetings:
            mk = norm(mtg["track"])
            if not mk:
                continue
            mt = merged.setdefault(mk, {"track": mtg["track"],
                                        "region": mtg.get("region", ""),
                                        "providers": set(), "races": {}})
            mt["providers"].add(prov_name)
            for race in mtg["races"]:
                rno = race.get("number")
                rk = str(rno)
                rc = mt["races"].setdefault(rk, {"number": rno,
                                                 "name": race.get("name", ""),
                                                 "distance": race.get("distance"),
                                                 "runners": {}})
                rc["distance"] = rc["distance"] or race.get("distance")
                for rn in race["runners"]:
                    hk = norm(rn["name"])
                    if not hk:
                        continue
                    cur = rc["runners"].setdefault(hk, empty_runner(rn["name"]))
                    cur["sources"].append(prov_name)
                    for f in ("barrier", "number", "weight", "jockey", "trainer",
                              "age", "odds", "open_odds", "movement_pct"):
                        new = rn.get(f)
                        if new in (None, "", 0):
                            continue
                        if cur[f] in (None, "", 0):
                            cur[f] = new
                        elif f in ("odds", "open_odds", "movement_pct") and prov_name == "oddspro":
                            cur[f] = new                       # oddspro wins for market data
                        elif str(cur[f]) != str(new):
                            cur["conflicts"].append(f"{f}: {cur[f]} vs {new} ({prov_name})")

    # collapse dict structures back to lists
    out = []
    for mt in merged.values():
        races = []
        for rc in mt["races"].values():
            rc["runners"] = list(rc["runners"].values())
            races.append(rc)
        races.sort(key=lambda r: (r["number"] is None, r["number"]))
        out.append({"track": mt["track"], "region": mt["region"],
                    "providers": sorted(mt["providers"]), "races": races})
    out.sort(key=lambda m: m["track"])
    return out


async def build_reconciled(date: str) -> dict:
    """Fetch both providers (resilient), reconcile, cache."""
    hit = _cache.get(date)
    if hit and time.time() - hit[0] < CACHE_TTL:
        return hit[1]

    errors = {}
    provider_meetings = []
    async with httpx.AsyncClient() as client:
        try:
            meetings_raw = await fetch_oddspro_meetings_raw(client, date)
            movers_raw = await fetch_oddspro_movers_raw(client, date)
            provider_meetings.append(("oddspro", build_oddspro(meetings_raw, movers_raw)))
        except Exception as e:
            errors["oddspro"] = str(e)
        try:
            raw = await fetch_racingapi_raw(client, date)
            if "_skipped" not in raw:
                provider_meetings.append(("racingapi", parse_racingapi(raw)))
            else:
                errors["racingapi"] = raw["_skipped"]
        except Exception as e:
            errors["racingapi"] = str(e)

    data = {"date": date, "errors": errors,
            "meetings": reconcile(provider_meetings)}
    _cache[date] = (time.time(), data)
    return data


# ===========================================================================
# ENDPOINTS
# ===========================================================================
@app.get("/health")
def health():
    return {"ok": True,
            "oddspro_configured": True,
            "racingapi_configured": bool(RACING_API_USER and RACING_API_PASS),
            "au_date": today_au()}


@app.get("/meetings")
async def meetings(date: str = Query(default="")):
    date = date or today_au()
    d = await build_reconciled(date)
    return {"date": d["date"], "errors": d["errors"],
            "meetings": [{"track": m["track"], "region": m["region"],
                          "providers": m["providers"],
                          "race_count": len(m["races"])} for m in d["meetings"]]}


@app.get("/races")
async def races(date: str = Query(default=""), track: str = Query(...)):
    date = date or today_au()
    d = await build_reconciled(date)
    tk = norm(track)
    for m in d["meetings"]:
        if norm(m["track"]) == tk:
            return {"track": m["track"],
                    "races": [{"number": r["number"], "name": r["name"],
                               "distance": r["distance"],
                               "runner_count": len(r["runners"])} for r in m["races"]]}
    return {"track": track, "races": [], "note": "meeting not found for that date"}


@app.get("/runners")
async def runners(date: str = Query(default=""), track: str = Query(...),
                  race: int = Query(...)):
    date = date or today_au()
    d = await build_reconciled(date)
    tk = norm(track)
    for m in d["meetings"]:
        if norm(m["track"]) == tk:
            for r in m["races"]:
                if r["number"] == race:
                    return {"track": m["track"], "race": race,
                            "distance": r["distance"], "runners": r["runners"]}
    return {"track": track, "race": race, "runners": [],
            "note": "race not found for that date"}


@app.get("/debug/raw")
async def debug_raw(provider: str = Query(...), date: str = Query(default="")):
    """Inspect the real upstream JSON so you can confirm/adjust field mappings."""
    date = date or today_au()
    async with httpx.AsyncClient() as client:
        if provider == "oddspro_meetings":
            return await fetch_oddspro_meetings_raw(client, date)
        if provider == "oddspro_movers":
            return await fetch_oddspro_movers_raw(client, date)
        if provider == "racingapi":
            return await fetch_racingapi_raw(client, date)
    return {"error": "provider must be oddspro_meetings | oddspro_movers | racingapi"}
