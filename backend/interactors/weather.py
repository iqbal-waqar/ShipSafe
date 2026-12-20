"""Was it, or will it be, raining at pickup? Fills the rain switch on the Predict page."""

from __future__ import annotations

from datetime import datetime

from backend.services import weather
from shipsafe.config import settings


def at_pickup(pickup: datetime) -> dict:
    """Weather in the pickup hour, or ``available: False`` so the user sets the switch by hand."""
    hour = int(pickup.timestamp()) // 3600 * 3600
    hours = weather.hours()
    now, after = hours.get(hour), hours.get(hour + 3600)
    # Open-Meteo reports the rain of the hour before each timestamp: 18:20 is covered by 19:00.
    if not now or not after or after["rain_mm"] is None:
        return {"available": False}
    return {
        "available": True,
        "raining": after["rain_mm"] >= settings.weather.rain_mm,
        "rain_mm": after["rain_mm"],
        "temperature_c": now["temperature_c"],
        "source": "Open-Meteo",
    }
