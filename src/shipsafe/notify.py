# ruff: noqa: E501  (inline-styled HTML email template lines are long by nature)
"""Customer notifications: turn a risk prediction into an email.

Templates are chosen by risk band and rendered twice: plain text (what the operator previews and
may edit) and a branded HTML version built from that same text. Delivery is through SMTP (Gmail
with an App Password works out of the box). When ``SMTP_USER``/``SMTP_PASSWORD`` are not set the
module runs in **dry-run** mode: the message is rendered and logged but nothing is sent, so demos,
tests and CI never need a real mailbox.
"""

from __future__ import annotations

import html
import logging
import os
import smtplib
from dataclasses import dataclass
from email.message import EmailMessage

from shipsafe.config import settings

log = logging.getLogger("shipsafe.notify")

BRAND = "ShipSafe Dispatch"

# One template per band: subject, headline shown in the HTML header, and the plain-text body.
# Paragraphs are separated by blank lines; the HTML renderer turns each into a <p>.
TEMPLATES: dict[str, dict[str, str]] = {
    "low": {
        "subject": "Your parcel {delivery_id} is on its way",
        "headline": "On track for on-time delivery",
        "status": "On schedule",
        "body": (
            "Hello,\n\n"
            "Good news: your parcel {delivery_id} has been dispatched and everything points to an "
            "on-time arrival.\n\n"
            "You don't need to do anything. We'll let you know the moment it is out for delivery.\n\n"
            "Thank you for choosing us."
        ),
    },
    "medium": {
        "subject": "Heads-up: parcel {delivery_id} may run a little late",
        "headline": "Your parcel may be slightly delayed",
        "status": "Possible delay",
        "body": (
            "Hello,\n\n"
            "Your parcel {delivery_id} has been dispatched. Because of {reasons}, there is a "
            "moderate chance it arrives a little later than planned.\n\n"
            "We are keeping an eye on it and will update you if anything changes. No action is "
            "needed from you.\n\n"
            "Thank you for your patience."
        ),
    },
    "high": {
        "subject": "Delay expected for parcel {delivery_id}",
        "headline": "We expect your parcel to be late",
        "status": "Delay expected",
        "body": (
            "Hello,\n\n"
            "We want to tell you early rather than late: your parcel {delivery_id} is likely to "
            "arrive later than planned because of {reasons}.\n\n"
            "Our dispatch team is already re-planning the route. We will send you a new estimated "
            "time as soon as the parcel is out for delivery.\n\n"
            "We're sorry for the inconvenience, and thank you for bearing with us."
        ),
    },
}

BAND_STYLE = {
    "low": {"colour": "#16a34a", "soft": "#e8f7ee", "label": "LOW RISK"},
    "medium": {"colour": "#ea7c0a", "soft": "#fff1e2", "label": "MEDIUM RISK"},
    "high": {"colour": "#dc2626", "soft": "#fdeaea", "label": "HIGH RISK"},
}


@dataclass(frozen=True)
class SmtpSettings:
    host: str
    port: int
    user: str | None
    password: str | None
    sender: str

    @property
    def configured(self) -> bool:
        return bool(
            self.user
            and self.password
            and "PASTE_" not in (self.password or "")
            and "YOUR_" not in (self.user or "")
        )

    @classmethod
    def from_env(cls) -> SmtpSettings:
        user = os.environ.get("SMTP_USER") or None
        return cls(
            host=os.environ.get("SMTP_HOST", "smtp.gmail.com"),
            port=int(os.environ.get("SMTP_PORT", "587")),
            user=user,
            # Google shows App Passwords in four blocks; spaces are not part of the secret.
            password=(os.environ.get("SMTP_PASSWORD") or "").replace(" ", "") or None,
            sender=os.environ.get("SMTP_FROM") or user or "shipsafe@localhost",
        )


def reasons_for(features: dict, raining: int) -> str:
    """Short human explanation of what pushed the risk up, from the model's own features."""
    parts = []
    hour = int(features.get("hour", 12))
    if hour in (8, 9) or hour in (17, 18, 19):
        parts.append("rush-hour traffic")
    elif hour >= 22 or hour <= 5:
        parts.append("a late-night pickup")
    if int(raining):
        parts.append("rain")
    if float(features.get("distance_km", 0)) >= 12:
        parts.append("a long route")
    if float(features.get("driver_late_rate", 0)) >= 0.35 and features.get("driver_deliveries", 0):
        parts.append("recent delays on this driver's route")
    if not parts:
        parts.append("current road conditions")
    return ", ".join(parts[:-1]) + (" and " if len(parts) > 1 else "") + parts[-1]


def render(band: str, context: dict) -> tuple[str, str]:
    """Subject and plain-text body for the band. The HTML version is built from the text."""
    t = TEMPLATES[band]
    return t["subject"].format(**context), t["body"].format(**context)


def render_html(band: str, context: dict, body_text: str) -> str:
    """Branded HTML email. Inline styles only, table layout, so it renders in every mail client."""
    t, s = TEMPLATES[band], BAND_STYLE[band]
    paragraphs = [p.strip() for p in body_text.split("\n\n") if p.strip()]
    body_html = "".join(
        f'<p style="margin:0 0 14px;font-size:15px;line-height:1.6;color:#1f2937">'
        f"{html.escape(p).replace(chr(10), '<br>')}</p>"
        for p in paragraphs
    )
    rows = [
        ("Parcel", context["delivery_id"]),
        ("Pickup", f"{context['pickup_local']} (Karachi)"),
        ("Distance", f"{context['distance_km']} km"),
        ("Conditions", context["reasons"][0].upper() + context["reasons"][1:]),
    ]
    # Each detail is its own small table: label on top, value below. Stacked rows never collide
    # on narrow screens, and Gmail's mobile app (which drops most CSS) renders them cleanly.
    rows_html = "".join(
        f'<tr><td style="padding:11px 0;{"" if i == len(rows) - 1 else "border-bottom:1px solid #e9edf3"}">'
        f'<div style="font-size:11px;letter-spacing:.8px;text-transform:uppercase;color:#6b7280;'
        f'font-weight:700;padding-bottom:3px">{html.escape(k)}</div>'
        f'<div style="font-size:15px;color:#111827;font-weight:600;line-height:1.4">'
        f"{html.escape(str(v))}</div></td></tr>"
        for i, (k, v) in enumerate(rows)
    )
    headline = html.escape(t["headline"].format(**context))
    brand = html.escape(BRAND)
    return f"""<!doctype html>
<html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="color-scheme" content="light"><meta name="supported-color-schemes" content="light">
<title>{html.escape(t["subject"].format(**context))}</title></head>
<body style="margin:0;padding:0;background:#f3f5f9;font-family:-apple-system,Segoe UI,Roboto,Helvetica,Arial,sans-serif;-webkit-text-size-adjust:100%">
<table role="presentation" width="100%" cellpadding="0" cellspacing="0" style="background:#f3f5f9;padding:20px 10px">
<tr><td align="center">
<table role="presentation" width="100%" cellpadding="0" cellspacing="0" style="max-width:600px;background:#ffffff;border-radius:16px;overflow:hidden">

  <!-- header: brand row, then badge row, so nothing wraps on a phone -->
  <tr><td style="background:#1d4ed8;background-image:linear-gradient(135deg,#0b1b3a,#1d4ed8);padding:22px 24px 20px">
    <table role="presentation" cellpadding="0" cellspacing="0"><tr>
      <td style="vertical-align:middle;padding-right:10px">
        <div style="width:30px;height:30px;border-radius:8px;background:#60a5fa;text-align:center;line-height:30px;font-size:16px">&#128230;</div>
      </td>
      <td style="vertical-align:middle;color:#ffffff;font-size:17px;font-weight:800;letter-spacing:-.2px;white-space:nowrap">{brand}</td>
    </tr></table>
    <div style="margin-top:14px">
      <span style="display:inline-block;padding:5px 12px;border-radius:999px;background:{s['colour']};color:#ffffff;font-size:11px;font-weight:800;letter-spacing:1px;white-space:nowrap">{s['label']}</span>
    </div>
  </td></tr>

  <!-- status + headline + body -->
  <tr><td style="padding:26px 24px 4px">
    <div style="display:inline-block;padding:5px 11px;border-radius:999px;background:{s['soft']};color:{s['colour']};font-size:11px;font-weight:700;letter-spacing:.6px;text-transform:uppercase;margin-bottom:12px;white-space:nowrap">{html.escape(t['status'])}</div>
    <h1 style="margin:0 0 16px;font-size:21px;line-height:1.3;color:#0f1a2a;letter-spacing:-.3px">{headline}</h1>
    {body_html}
  </td></tr>

  <!-- details card -->
  <tr><td style="padding:6px 24px 24px">
    <table role="presentation" width="100%" cellpadding="0" cellspacing="0" style="background:#f8fafc;border:1px solid #e5e9f0;border-radius:12px">
      <tr><td style="padding:4px 16px 6px">
        <table role="presentation" width="100%" cellpadding="0" cellspacing="0">{rows_html}</table>
      </td></tr>
    </table>
  </td></tr>

  <tr><td style="padding:0 24px 26px;color:#6b7280;font-size:12px;line-height:1.6">
    You are receiving this because a parcel addressed to you was dispatched today. Estimates are
    based on live conditions and may change. Reply to this email if you need help.
  </td></tr>
</table>
<p style="margin:16px 0 0;color:#9ca3af;font-size:11px">{brand} · Karachi</p>
</td></tr></table>
</body></html>"""


def send_email(
    to: str, subject: str, body: str, html_body: str | None = None, smtp: SmtpSettings | None = None
) -> dict:
    """Send (or dry-run) one email with a text part and an optional HTML part."""
    smtp = smtp or SmtpSettings.from_env()
    if not smtp.configured:
        log.info("dry-run email to %s: %s", to, subject)
        return {"status": "dry_run", "detail": "SMTP not configured; email rendered but not sent"}

    msg = EmailMessage()
    msg["Subject"] = subject
    msg["From"] = smtp.sender
    msg["To"] = to
    msg.set_content(body)
    if html_body:
        msg.add_alternative(html_body, subtype="html")
    try:
        with smtplib.SMTP(smtp.host, smtp.port, timeout=20) as server:
            server.starttls()
            server.login(smtp.user, smtp.password)
            server.send_message(msg)
        return {"status": "sent", "detail": f"sent via {smtp.host}"}
    except smtplib.SMTPAuthenticationError:
        return {
            "status": "failed",
            "detail": "SMTP login failed: check SMTP_USER and the App Password",
        }
    except Exception as exc:  # noqa: BLE001 - surface any transport error to the operator
        return {"status": "failed", "detail": f"{type(exc).__name__}: {exc}"}


def risk_bands() -> dict[str, float]:
    return settings.serving.risk_bands
