"""CSV ingestion + validation (guide sections 8 and FR-01/FR-02).

``validate_csv`` turns raw uploaded bytes into accepted records plus a
data-quality report with reason codes. It never raises for bad *rows*; it
raises ``DatasetValidationError`` only when the *file* is unusable.
"""
from __future__ import annotations

import io
import uuid
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone

import pandas as pd

from app.services.preprocessing import clean_text, content_hash

REQUIRED_COLUMNS = ("text", "timestamp")
OPTIONAL_COLUMNS = ("message_id", "source", "product", "language", "issue_label", "incident_id")
ALLOWED_EXTENSIONS = (".csv",)

# Row-level reason codes (stable strings returned by the API).
EMPTY_TEXT = "EMPTY_TEXT"
INVALID_TIMESTAMP = "INVALID_TIMESTAMP"
TIMESTAMP_NO_TIMEZONE = "TIMESTAMP_NO_TIMEZONE"
DUPLICATE = "DUPLICATE"
DUPLICATE_ID = "DUPLICATE_MESSAGE_ID"


class DatasetValidationError(ValueError):
    """File-level problem. ``code`` is a stable machine-readable error code."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.message = message


@dataclass
class ValidationResult:
    records: list[dict]
    rejected: list[dict]  # {"row": int, "reason": str}
    report: dict = field(default_factory=dict)


def parse_timestamp(value: str, assume_utc: bool = False) -> tuple[datetime | None, str | None]:
    """Parse one timestamp. Returns (utc_datetime, error_code)."""
    if value is None or not str(value).strip():
        return None, INVALID_TIMESTAMP
    try:
        ts = pd.Timestamp(str(value).strip())
    except (ValueError, TypeError, OverflowError):
        return None, INVALID_TIMESTAMP
    if pd.isna(ts):
        return None, INVALID_TIMESTAMP
    if ts.tzinfo is None:
        if not assume_utc:
            return None, TIMESTAMP_NO_TIMEZONE
        ts = ts.tz_localize("UTC")
    return ts.tz_convert("UTC").to_pydatetime(), None


def validate_csv(
    data: bytes,
    filename: str = "upload.csv",
    max_bytes: int = 10 * 1024 * 1024,
    max_rows: int = 50_000,
    assume_utc: bool = False,
) -> ValidationResult:
    if not filename.lower().endswith(ALLOWED_EXTENSIONS):
        raise DatasetValidationError("UNSUPPORTED_FILE_TYPE", "Only .csv files are accepted.")
    if len(data) == 0:
        raise DatasetValidationError("EMPTY_FILE", "The uploaded file is empty.")
    if len(data) > max_bytes:
        raise DatasetValidationError("FILE_TOO_LARGE", f"File exceeds the {max_bytes} byte limit.")
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise DatasetValidationError("INVALID_ENCODING", "File must be UTF-8 encoded.") from exc
    if "\x00" in text:
        raise DatasetValidationError("MALFORMED_CSV", "File looks binary, not CSV.")
    try:
        df = pd.read_csv(io.StringIO(text), dtype=str, keep_default_na=False)
    except (pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
        raise DatasetValidationError("MALFORMED_CSV", "Could not parse the file as CSV.") from exc

    df.columns = [str(c).strip().lower() for c in df.columns]
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise DatasetValidationError("MISSING_COLUMNS", f"Missing required column(s): {', '.join(missing)}.")
    if len(df) == 0:
        raise DatasetValidationError("NO_ROWS", "The CSV has a header but no data rows.")
    if len(df) > max_rows:
        raise DatasetValidationError("TOO_MANY_ROWS", f"File has {len(df)} rows; the limit is {max_rows}.")

    records: list[dict] = []
    rejected: list[dict] = []
    seen_keys: set[tuple] = set()
    seen_ids: set[str] = set()

    for i, row in enumerate(df.to_dict("records")):
        row_no = i + 2  # 1-based + header line, matches spreadsheet row numbers
        original = row.get("text", "")
        cleaned = clean_text(original)
        if not cleaned:
            rejected.append({"row": row_no, "reason": EMPTY_TEXT})
            continue
        ts, err = parse_timestamp(row.get("timestamp", ""), assume_utc=assume_utc)
        if err:
            rejected.append({"row": row_no, "reason": err})
            continue
        h = content_hash(cleaned)
        source = (row.get("source") or "").strip() or None
        # Exact duplicate = same normalised text, same instant, same source.
        key = (h, ts, source)
        if key in seen_keys:
            rejected.append({"row": row_no, "reason": DUPLICATE})
            continue
        mid = (row.get("message_id") or "").strip() or f"gen-{uuid.uuid4().hex[:12]}"
        if mid in seen_ids:
            rejected.append({"row": row_no, "reason": DUPLICATE_ID})
            continue
        seen_keys.add(key)
        seen_ids.add(mid)
        records.append(
            {
                "message_id": mid,
                "original_text": original,
                "cleaned_text": cleaned,
                "timestamp": ts,
                "original_timestamp": str(row.get("timestamp")),
                "source": source,
                "product": (row.get("product") or "").strip() or None,
                "language": (row.get("language") or "").strip() or None,
                "issue_label": (row.get("issue_label") or "").strip() or None,
                "incident_id": (row.get("incident_id") or "").strip() or None,
                "content_hash": h,
            }
        )

    reasons = Counter(r["reason"] for r in rejected)
    times = [r["timestamp"] for r in records]
    report = {
        "total_rows": len(df),
        "accepted": len(records),
        "rejected": len(rejected),
        "duplicates": reasons.get(DUPLICATE, 0) + reasons.get(DUPLICATE_ID, 0),
        "reasons": dict(reasons),
        "rejected_examples": rejected[:20],
        "time_coverage": {
            "start": min(times).isoformat() if times else None,
            "end": max(times).isoformat() if times else None,
        },
        "columns": list(df.columns),
        "validated_at": datetime.now(timezone.utc).isoformat(),
    }
    return ValidationResult(records=records, rejected=rejected, report=report)
