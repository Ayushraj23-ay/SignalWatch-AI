import pytest

from app.services.validation import DatasetValidationError, validate_csv
from conftest import make_csv


def codes(fn):
    with pytest.raises(DatasetValidationError) as e:
        fn()
    return e.value.code


def test_valid_rows_and_report():
    r = validate_csv(make_csv(["login fails,2026-01-01T10:00:00Z,app", "app slow,2026-01-02T10:00:00+05:30,app"]))
    assert r.report["accepted"] == 2 and r.report["rejected"] == 0
    assert r.report["time_coverage"]["start"].startswith("2026-01-01T10:00")


@pytest.mark.parametrize("data,name,code", [
    (b"", "a.csv", "EMPTY_FILE"),
    (b"text,timestamp\n", "a.csv", "NO_ROWS"),
    (b"foo,bar\n1,2\n", "a.csv", "MISSING_COLUMNS"),
    (b"text,timestamp\nx,2026-01-01T00:00:00Z\n", "a.txt", "UNSUPPORTED_FILE_TYPE"),
    (b'text,timestamp\n"unclosed,2026-01-01T00:00:00Z\n', "a.csv", "MALFORMED_CSV"),
    (b"\xff\xfe\x00bad", "a.csv", "INVALID_ENCODING"),
])
def test_file_level_errors(data, name, code):
    assert codes(lambda: validate_csv(data, name)) == code


def test_size_and_row_limits():
    big = make_csv([f"msg {i},2026-01-01T00:00:00Z,a" for i in range(50)])
    assert codes(lambda: validate_csv(big, max_bytes=100)) == "FILE_TOO_LARGE"
    assert codes(lambda: validate_csv(big, max_rows=10)) == "TOO_MANY_ROWS"


def test_row_level_reason_codes():
    r = validate_csv(make_csv([
        ",2026-01-01T00:00:00Z,a",           # empty text
        "   ,2026-01-01T00:00:00Z,a",        # whitespace only
        "hello,not-a-date,a",                # invalid timestamp
        "hello,2026-01-01 10:00:00,a",       # no timezone
        "dup msg,2026-01-01T00:00:00Z,a",
        "dup msg,2026-01-01T00:00:00Z,a",    # exact duplicate
        "DUP   msg,2026-01-01T00:00:00Z,a",  # duplicate after normalisation
    ]))
    assert r.report["reasons"] == {"EMPTY_TEXT": 2, "INVALID_TIMESTAMP": 1, "TIMESTAMP_NO_TIMEZONE": 1, "DUPLICATE": 2}
    assert r.report["accepted"] == 1 and r.report["duplicates"] == 2
    assert {x["row"] for x in r.rejected} == {2, 3, 4, 5, 7, 8}


def test_naive_timestamps_can_be_assumed_utc():
    r = validate_csv(make_csv(["hello,2026-01-01 10:00:00,a"]), assume_utc=True)
    assert r.records[0]["timestamp"].isoformat() == "2026-01-01T10:00:00+00:00"


def test_mixed_timezones_normalised_to_utc():
    r = validate_csv(make_csv(["a,2026-01-01T10:00:00+05:30,x", "b,2026-01-01T04:30:00Z,x", "c,2026-01-01T00:30:00-04:00,x"]))
    assert {rec["timestamp"].isoformat() for rec in r.records} == {"2026-01-01T04:30:00+00:00"}
    assert r.records[0]["original_timestamp"] == "2026-01-01T10:00:00+05:30"


def test_unicode_emoji_multilingual_and_long_text():
    long_text = "crash " * 2000
    r = validate_csv(make_csv([
        "पेमेंट हो गया लेकिन ऑर्डर नहीं बना 😡,2026-01-01T00:00:00Z,a",
        "支付成功但订单丢失,2026-01-01T00:00:00Z,a",
        f"{long_text},2026-01-01T00:00:00Z,a",
    ]))
    assert r.report["accepted"] == 3
    assert "😡" in r.records[0]["original_text"]
    assert len(r.records[2]["cleaned_text"]) <= 2000 and r.records[2]["original_text"] == long_text


def test_original_text_preserved_and_ids_generated():
    r = validate_csv(make_csv(['"  Payment   FAILED  ",2026-01-01T00:00:00Z,a']))
    rec = r.records[0]
    assert rec["original_text"] == "  Payment   FAILED  " and rec["cleaned_text"] == "Payment FAILED"
    assert rec["message_id"].startswith("gen-")


def test_duplicate_message_ids_rejected():
    r = validate_csv(make_csv(["m1,a,2026-01-01T00:00:00Z", "m1,b,2026-01-01T00:00:00Z"], header="message_id,text,timestamp"))
    assert r.report["reasons"] == {"DUPLICATE_MESSAGE_ID": 1}
