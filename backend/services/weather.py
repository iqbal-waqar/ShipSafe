"""Hourly weather from Open-Meteo (free, no key). Only the city's coordinates are sent."""

from __future__ import annotations

import logging
import threading
import time

import httpx

from shipsafe.config import settings

log = logging.getLogger("shipsafe.api")
URL = "https://api.open-meteo.com/v1/forecast"
FRESH_SECONDS = 15 * 60
RETRY_SECONDS = 60  # after a failure, so that a broken service cannot slow every request

_lock = threading.Lock()
_cache: dict = {"until": 0.0, "hours": {}}


def _fetch() -> dict[int, dict]:
    w = settings.weather
    r = httpx.get(
        URL,
        params={
            "latitude": w.latitude,
            "longitude": w.longitude,
            "hourly": "precipitation,temperature_2m",
            "timeformat": "unixtime",
            "timezone": "GMT",
            "past_days": w.past_days,
            "forecast_days": w.forecast_days,
        },
        timeout=5,
    )
    r.raise_for_status()
    h = r.json()["hourly"]
    return {
        t: {"rain_mm": mm, "temperature_c": temp}
        for t, mm, temp in zip(h["time"], h["precipitation"], h["temperature_2m"], strict=True)
    }


def hours() -> dict[int, dict]:
    """Weather by hour (unix time). Empty when the service cannot be reached."""
    with _lock:
        if time.monotonic() >= _cache["until"]:
            try:
                _cache.update(hours=_fetch(), until=time.monotonic() + FRESH_SECONDS)
            except Exception as exc:  # noqa: BLE001 - weather is a convenience, never a failure
                log.warning("weather unavailable: %s", exc)
                _cache.update(hours={}, until=time.monotonic() + RETRY_SECONDS)
        return _cache["hours"]
