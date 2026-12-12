"""Replay the first live week through the running API, then post the real outcomes.

Fills the prediction store so the Monitoring page and ``python -m shipsafe.monitor --from-store``
have something to show in a demo.

    python scripts/replay_live.py --api http://localhost:8000 --limit 400
"""

from __future__ import annotations

import argparse
import os

import httpx
import pandas as pd

from shipsafe.config import settings


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--api", default=os.environ.get("SHIPSAFE_API_URL", "http://localhost:8000"))
    ap.add_argument("--limit", type=int, default=None, help="only the first N deliveries")
    ap.add_argument("--batch", type=int, default=200)
    args = ap.parse_args(argv)

    headers = (
        {"X-API-Key": os.environ["SHIPSAFE_API_KEY"]} if os.environ.get("SHIPSAFE_API_KEY") else {}
    )
    df = pd.read_csv(settings.paths.live_data, dtype={"driver_id": str, "delivery_id": str})
    if args.limit:
        df = df.head(args.limit)

    sent = 0
    with httpx.Client(base_url=args.api, headers=headers, timeout=60) as client:
        for start in range(0, len(df), args.batch):
            chunk = df.iloc[start : start + args.batch]
            deliveries = chunk.drop(columns=["late"]).to_dict("records")
            r = client.post("/predict/batch", json={"deliveries": deliveries})
            r.raise_for_status()
            sent += len(deliveries)
        r = client.post(
            "/outcome", json={"outcomes": df[["delivery_id", "late"]].to_dict("records")}
        )
        r.raise_for_status()
        print(f"sent {sent} predictions and {r.json()['recorded']} outcomes to {args.api}")
        print("store:", client.get("/stats").json())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
