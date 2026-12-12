"""Move ``production`` back to the version tagged ``previous``. One command.

python scripts/rollback.py --reason "live AUC dropped" --by basim
"""

from __future__ import annotations

import argparse
import os

import httpx

from shipsafe.promote import rollback
from shipsafe.tracking import setup_mlflow


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reason", default="manual rollback")
    ap.add_argument("--by", default=os.environ.get("USER", "operator"))
    ap.add_argument(
        "--api",
        default=os.environ.get("SHIPSAFE_API_URL", "http://localhost:8000"),
        help="API base URL to notify (POST /reload); skipped if unreachable",
    )
    args = ap.parse_args(argv)

    setup_mlflow()
    restored, demoted = rollback(reason=args.reason, actor=args.by)
    print(f"production -> v{restored} (restored); v{demoted} is now 'previous'")
    try:
        headers = (
            {"X-API-Key": os.environ["SHIPSAFE_API_KEY"]}
            if os.environ.get("SHIPSAFE_API_KEY")
            else {}
        )
        r = httpx.post(f"{args.api}/reload", headers=headers, timeout=30)
        print(f"API reload: {r.status_code} {r.json()}")
    except Exception as exc:  # noqa: BLE001
        print(f"API not notified ({exc}); it will pick up the alias on its next /reload")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
