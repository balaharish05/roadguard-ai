"""
Hospital emergency zones for RoadGuard AI.

A pothole that is within HOSPITAL_RADIUS_M metres of a hospital is flagged as an EMERGENCY.
This flag is completely separate from the High / Medium / Low priority (which comes from repeated complaints and size).

Hospital locations come from OpenStreetMap (Overpass API). They are downloaded once in the background,
saved in data/hospitals_cache.json and reused, so the server never waits for the internet.
"""
import json
import math
import os
import threading
import time

import requests

HOSPITAL_RADIUS_M = 500            # pothole this close to a hospital = EMERGENCY

# Area searched for hospitals (default: Madurai). Can be changed in .env
CENTER_LAT = float(os.getenv("HOSPITAL_CENTER_LAT", "9.9252"))
CENTER_LON = float(os.getenv("HOSPITAL_CENTER_LON", "78.1198"))
SEARCH_RADIUS_M = int(float(os.getenv("HOSPITAL_SEARCH_KM", "30")) * 1000)

CACHE_FILE = os.path.join("data", "hospitals_cache.json")
CACHE_REFRESH_DAYS = 30            # download again when the saved list is older than this
RETRY_SECONDS = 300                # wait this long before trying a failed download again

# Add hospitals that OpenStreetMap does not have, for example:
# EXTRA_HOSPITALS = [{"name": "My Local Hospital", "lat": 9.9300, "lon": 78.1200}]
EXTRA_HOSPITALS = []

OVERPASS_URLS = [
    "https://overpass-api.de/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
]

_lock = threading.Lock()
_hospitals = None                  # list in memory (None = not loaded yet)
_loading = False
_last_try = 0.0


def haversine_m(lat1, lon1, lat2, lon2):
    """Distance in metres between two points on the earth."""
    r = 6371000.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = p2 - p1
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


# ---------- saved list ----------
def _read_cache():
    """Returns (list, age_in_days) or (None, None)."""
    try:
        with open(CACHE_FILE, encoding="utf-8") as f:
            data = json.load(f)
        items = [h for h in data if "lat" in h and "lon" in h]
        if not items:
            return None, None
        age = (time.time() - os.path.getmtime(CACHE_FILE)) / 86400
        return items, age
    except Exception:
        return None, None


def _write_cache(items):
    os.makedirs(os.path.dirname(CACHE_FILE), exist_ok=True)
    with open(CACHE_FILE, "w", encoding="utf-8") as f:
        json.dump(items, f)


# ---------- download from OpenStreetMap ----------
def _download():
    query = (
        f'[out:json][timeout:40];'
        f'nwr["amenity"="hospital"](around:{SEARCH_RADIUS_M},{CENTER_LAT},{CENTER_LON});'
        f'out center tags;'
    )
    last_error = None
    for url in OVERPASS_URLS:
        try:
            r = requests.post(
                url, data={"data": query}, timeout=60,
                headers={"User-Agent": "RoadGuardAI-college-project/1.0"},
            )
            r.raise_for_status()
            found, seen = [], set()
            for el in r.json().get("elements", []):
                lat = el.get("lat", (el.get("center") or {}).get("lat"))
                lon = el.get("lon", (el.get("center") or {}).get("lon"))
                if lat is None or lon is None:
                    continue
                tags = el.get("tags") or {}
                name = tags.get("name") or tags.get("name:en") or "Hospital"
                key = (name, round(lat, 4), round(lon, 4))
                if key in seen:
                    continue
                seen.add(key)
                found.append({"name": name, "lat": float(lat), "lon": float(lon)})
            if not found:
                raise RuntimeError("OpenStreetMap returned no hospitals")
            return found
        except Exception as e:
            last_error = e
    raise last_error


def _download_worker():
    global _hospitals, _loading
    try:
        items = _download()
        _write_cache(items)
        _hospitals = items
        print(f"HOSPITALS: loaded {len(items)} hospitals from OpenStreetMap")
    except Exception as e:
        print("HOSPITALS: download failed:", str(e)[:150])
    finally:
        _loading = False


def _start_download():
    """Starts one background download (never blocks the server)."""
    global _loading, _last_try
    with _lock:
        if _loading or time.time() - _last_try < RETRY_SECONDS:
            return
        _loading = True
        _last_try = time.time()
    threading.Thread(target=_download_worker, daemon=True).start()


def get_hospitals():
    """
    List of hospitals: [{"name", "lat", "lon"}, ...].
    Returns what is available right now. If nothing is saved yet, the download starts in the background
    and this returns only EXTRA_HOSPITALS until it finishes.
    """
    global _hospitals
    if _hospitals is None:
        items, age = _read_cache()
        if items:
            _hospitals = items
            if age is not None and age > CACHE_REFRESH_DAYS:
                _start_download()
        else:
            _start_download()
    return list(_hospitals or []) + EXTRA_HOSPITALS


def nearest_hospital(lat, lon, hospitals=None):
    """Returns (hospital, distance_in_metres), or (None, None) when no hospital data is loaded."""
    if hospitals is None:
        hospitals = get_hospitals()
    best, best_d = None, None
    for h in hospitals:
        d = haversine_m(lat, lon, h["lat"], h["lon"])
        if best_d is None or d < best_d:
            best, best_d = h, d
    return best, best_d