"""Grounded alert summaries (guide sections 12.2 - 12.3).

Default: a deterministic template built only from the evidence bundle.
Optional: any text generator (e.g. a local LLM) can be plugged in through
``generate_fn``; its output is accepted ONLY if ``check_grounding`` passes,
otherwise we fall back to the template. No external API is called by default,
so raw feedback never leaves the machine.
"""
from __future__ import annotations

import re
from typing import Callable

from app.services.evidence import MissingEvidenceError

TEMPLATE_VERSION = "template-1.0"

# Phrases asserting causality - not allowed: text volume cannot prove root cause.
ROOT_CAUSE_PATTERNS = [
    r"\broot cause\b(?! (?:is )?(?:not|unknown|unconfirmed))",
    r"\bcaused by\b",
    r"\bdue to\b",
    r"\bbecause of\b",
    r"\bthe cause (?:is|was)\b",
    r"\bresulted from\b",
]
_NUM = re.compile(r"(?<![\w.])\d+(?:\.\d+)?(?![\w])")
_MSG_ID = re.compile(r"\[id:([^\]]+)\]")


def template_summary(bundle: dict) -> str:
    if not bundle.get("representative_messages"):
        raise MissingEvidenceError("Bundle has no representative messages.")
    base = bundle.get("baseline")
    base_txt = f"a historical baseline of {base:g}" if base is not None else "a fixed threshold"
    examples = "; ".join(
        f"\"{m['text'][:120]}\" [id:{m['message_id']}]" for m in bundle["representative_messages"][:3]
    )
    return (
        f"Observation: messages in group '{bundle['cluster_label']}' reached {bundle['observed']} in the window "
        f"{bundle['window_start'][:16]} to {bundle['window_end'][:16]} UTC, compared with {base_txt} "
        f"({bundle['detector']['name']} v{bundle['detector']['version']}). "
        f"Examples: {examples}. "
        "Hypothesis: this may indicate an emerging issue in this area. "
        "This is a candidate alert for human investigation; it does not establish a root cause."
    )


def _allowed_numbers(bundle: dict) -> set[str]:
    nums: set[str] = set()

    def add(x):
        if x is None:
            return
        if isinstance(x, (int, float)):
            nums.update({f"{x:g}", str(int(x)) if float(x).is_integer() else f"{x:g}"})
        else:
            nums.update(_NUM.findall(str(x)))

    for key in ("observed", "peak", "baseline", "threshold", "messages_in_window", "run_id", "cluster_id"):
        add(bundle.get(key))
    for key in ("window_start", "window_end", "cluster_label", "reason"):
        add(bundle.get(key))
    for v in bundle.get("detector", {}).values():
        add(v)
    for m in bundle.get("representative_messages", []):
        add(m.get("text"))
        add(m.get("timestamp"))
    return nums


def check_grounding(summary: str, bundle: dict) -> list[str]:
    """Return a list of problems; empty list == grounded."""
    problems: list[str] = []
    if not bundle.get("representative_messages"):
        problems.append("missing_evidence")
    allowed = _allowed_numbers(bundle)
    stripped = _MSG_ID.sub("", summary)
    for n in _NUM.findall(stripped):
        if n not in allowed:
            problems.append(f"unsupported_number:{n}")
    valid_ids = {m["message_id"] for m in bundle.get("representative_messages", [])}
    for mid in _MSG_ID.findall(summary):
        if mid not in valid_ids:
            problems.append(f"unknown_message_id:{mid}")
    # Disclaimers such as "does not establish a root cause" are allowed.
    low = re.sub(r"\b(?:does not|doesn't|cannot|can't|do not) (?:establish|prove|confirm|determine|identify) (?:a |the )?root cause", "", summary.lower())
    for pat in ROOT_CAUSE_PATTERNS:
        if re.search(pat, low):
            problems.append(f"root_cause_claim:{pat}")
    return problems


def summarize(bundle: dict, generate_fn: Callable[[dict], str] | None = None) -> dict:
    """Return {"text", "method", "version", "grounding_problems"}."""
    if generate_fn is not None:
        try:
            text = generate_fn(bundle)
            problems = check_grounding(text, bundle)
            if not problems:
                return {"text": text, "method": "generator", "version": getattr(generate_fn, "version", "custom"), "grounding_problems": []}
            rejected = problems
        except Exception as exc:  # generator unavailable -> template fallback (12.3)
            rejected = [f"generator_error:{type(exc).__name__}"]
    else:
        rejected = []
    text = template_summary(bundle)
    return {"text": text, "method": "template", "version": TEMPLATE_VERSION, "grounding_problems": check_grounding(text, bundle), "rejected_generator_problems": rejected}
