import numpy as np
import pandas as pd
import pytest

from app.services.detection import CandidateAlert, DetectorConfig
from app.services.evidence import MissingEvidenceError, build_evidence_bundle
from app.services.summarization import check_grounding, summarize, template_summary


def alert(name="robust_mad"):
    return CandidateAlert(
        cluster_id=3, window_start=pd.Timestamp("2026-01-10", tz="UTC"), window_end=pd.Timestamp("2026-01-11", tz="UTC"),
        observed=68, baseline=12.0, threshold=20.5, peak=68, detector=DetectorConfig(name=name).to_dict(),
        baseline_period=("2025-12-27T00:00:00+00:00", "2026-01-10T00:00:00+00:00"),
    )


def members():
    return pd.DataFrame({
        "message_id": ["a", "b", "c", "old"],
        "cleaned_text": ["UPI successful but order missing", "money debited and checkout failed",
                         "payment went through but nothing was created", "old message"],
        "timestamp": pd.to_datetime(["2026-01-10T05:00Z", "2026-01-10T06:00Z", "2026-01-10T07:00Z", "2026-01-01T00:00Z"]),
        "source": ["app", "app", "ticket", "app"],
    })


def test_bundle_contains_rationale_and_evidence_in_window_only():
    vec = np.eye(4, dtype=np.float32)[[0, 1, 0, 0]]
    b = build_evidence_bundle(alert(), 9, "payment / order", members(), vec, np.array([1, 0, 0, 0], np.float32))
    for key in ("window_start", "window_end", "observed", "baseline", "threshold", "detector", "representative_messages", "run_id"):
        assert key in b
    ids = [m["message_id"] for m in b["representative_messages"]]
    assert "old" not in ids and ids[-1] == "b"  # most central first
    assert b["observed"] == 68 and b["baseline"] == 12.0 and "baseline 12" in b["reason"]


def test_missing_evidence_raises():
    m = members().iloc[3:]
    with pytest.raises(MissingEvidenceError):
        build_evidence_bundle(alert(), 1, "x", m)
    with pytest.raises(MissingEvidenceError):
        template_summary({"representative_messages": []})


def test_template_summary_is_grounded_and_has_no_root_cause():
    b = build_evidence_bundle(alert(), 1, "payment / order", members())
    s = summarize(b)
    assert s["method"] == "template" and s["grounding_problems"] == []
    assert "68" in s["text"] and "12" in s["text"] and "does not establish a root cause" in s["text"]


def test_grounding_flags_root_cause_numbers_and_ids():
    b = build_evidence_bundle(alert(), 1, "payment / order", members())
    problems = check_grounding("Orders failed due to a payment gateway outage affecting 500 users [id:zzz]", b)
    assert any(p.startswith("root_cause_claim") for p in problems)
    assert "unsupported_number:500" in problems and "unknown_message_id:zzz" in problems
    assert check_grounding("Count rose from 12 to 68 [id:a]. Root cause unknown.", b) == []


def test_generator_output_rejected_falls_back_to_template():
    b = build_evidence_bundle(alert(), 1, "payment", members())
    bad = summarize(b, generate_fn=lambda _: "This was caused by the payment service.")
    assert bad["method"] == "template" and bad["rejected_generator_problems"]
    good = summarize(b, generate_fn=lambda _: "Messages rose from 12 to 68 in one day; possible checkout issue.")
    assert good["method"] == "generator"

    def broken(_):
        raise ConnectionError

    assert summarize(b, generate_fn=broken)["method"] == "template"


def test_fixed_threshold_bundle_has_no_baseline():
    a = alert("fixed_threshold")
    a.baseline, a.threshold = float("nan"), 10.0
    b = build_evidence_bundle(a, 1, "x", members())
    assert b["baseline"] is None and "fixed threshold" in b["reason"]
    assert summarize(b)["grounding_problems"] == []
