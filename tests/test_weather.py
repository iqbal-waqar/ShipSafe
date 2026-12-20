"""Live weather for the rain switch. The service is faked: tests never use the network."""

from __future__ import annotations

from datetime import UTC, datetime

import httpx
import pytest

from backend.services import weather

SIX_PM = int(datetime(2026, 12, 20, 13, tzinfo=UTC).timestamp())  # 18:00 in Karachi


@pytest.fixture
def service(monkeypatch):
    """Dry until 18:00, 1.2 mm between 18:00 and 19:00, and no value after that."""
    calls = []

    def get(url, params, timeout):
        calls.append(params)
        body = {
            "hourly": {
                "time": [SIX_PM - 3600, SIX_PM, SIX_PM + 3600, SIX_PM + 7200],
                "precipitation": [0.0, 0.0, 1.2, None],
                "temperature_2m": [25.0, 24.0, 23.0, 22.0],
            }
        }
        return httpx.Response(200, json=body, request=httpx.Request("GET", url))

    monkeypatch.setattr(weather.httpx, "get", get)
    monkeypatch.setattr(weather, "_cache", {"until": 0.0, "hours": {}})
    return calls


def ask(client, time):
    return client.get("/weather", params={"time": time}).json()


def test_rain_is_read_from_the_hour_that_contains_the_pickup(api_client, service):
    wet = ask(api_client, "2026-12-20T13:20:00Z")
    assert wet["raining"] is True and wet["rain_mm"] == 1.2 and wet["temperature_c"] == 24.0
    assert ask(api_client, "2026-12-20T12:59:00Z")["raining"] is False


def test_unknown_hours_are_left_to_the_user(api_client, service):
    assert ask(api_client, "2026-12-20T14:30:00Z") == {"available": False}  # no value yet
    assert ask(api_client, "2030-01-01T00:00:00Z") == {"available": False}


def test_the_forecast_is_cached_and_sends_only_the_city(api_client, service):
    ask(api_client, "2026-12-20T13:20:00Z")
    ask(api_client, "2026-12-20T13:40:00Z")
    assert len(service) == 1
    assert set(service[0]) == {
        "latitude",
        "longitude",
        "hourly",
        "timeformat",
        "timezone",
        "past_days",
        "forecast_days",
    }


def test_an_outage_does_not_break_the_page(api_client, monkeypatch):
    tries = []

    def down(*args, **kwargs):
        tries.append(1)
        raise httpx.ConnectError("no route")

    monkeypatch.setattr(weather.httpx, "get", down)
    monkeypatch.setattr(weather, "_cache", {"until": 0.0, "hours": {}})
    assert ask(api_client, "2026-12-20T13:20:00Z") == {"available": False}
    assert ask(api_client, "2026-12-20T13:20:00Z") == {"available": False}
    assert len(tries) == 1  # not tried again straight away


def test_weather_needs_a_login_and_a_time_zone(api_client, anon_client):
    assert anon_client.get("/weather?time=2026-12-20T13:00:00Z").status_code == 401
    assert api_client.get("/weather?time=2026-12-20T13:00:00").status_code == 422
