"""SMTP delivery of customer notifications (Gmail App Password or any SMTP server).

Templates and rendering are domain logic in :mod:`shipsafe.notify`; this module only knows how
to hand a finished message to the mail server, and whether a server is configured at all.
"""

from __future__ import annotations

from shipsafe import notify


def configured() -> bool:
    return notify.SmtpSettings.from_env().configured


def send(to: str, subject: str, text: str, html: str | None = None) -> dict:
    """Send (or dry-run) one email. Returns {"status": sent|dry_run|failed, "detail": ...}."""
    return notify.send_email(to, subject, text, html)
