"""Generate the SYNTHETIC evaluation stream (data/sample_synthetic.csv + data/incidents.csv).

Why synthetic: public feedback datasets rarely carry trustworthy incident-onset
labels, which the guide (7.1, 11.4) says are required before reporting
detection delay. A synthetic stream gives *controlled* onsets for a
reproducible experiment. Results on it do NOT prove real-world performance.

Design
* 150 days of e-commerce / app feedback, 11 steady background topics with
  Poisson noise, a weekend surge in delivery complaints (seasonality) and a
  one-day global "sale" surge (a non-incident volume spike).
* 10 injected incidents: 8 new issue types + 2 surges of existing topics.
  Each ramps up over a few days. Incident messages are written with varied
  paraphrases so that keyword rules cannot trivially match all of them.
* Random small blips (decoys) in background topics.
* Mixed timezone offsets (Z, +05:30, -05:00) to exercise timestamp handling.

Usage: python experiments/generate_synthetic.py [--seed 7]
"""
from __future__ import annotations

import argparse
import csv
import random
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
START = datetime(2026, 1, 5, tzinfo=timezone.utc)  # a Monday
N_DAYS = 150
SPLITS = {"history": (0, 60), "validation": (60, 105), "test": (105, 150)}

S = {  # slot fillers
    "item": ["shoes", "headphones", "phone case", "kurta", "mixer grinder", "laptop bag", "watch", "t-shirt", "backpack", "charger", "saree", "books", "water bottle", "jeans"],
    "days": ["2", "3", "4", "5", "6", "7", "10"],
    "amount": ["499", "799", "1299", "2499", "349", "1999", "899", "4500"],
    "pay": ["UPI", "my card", "net banking", "Paytm", "GPay", "PhonePe", "credit card", "debit card"],
    "device": ["Android", "iPhone", "Samsung phone", "Redmi", "OnePlus", "iPad", "Pixel"],
    "ver": ["5.2.0", "5.2.1", "the latest version", "the new update", "today's update"],
    "screen": ["home page", "product page", "cart", "orders section", "wishlist", "search results"],
    "code": ["SAVE20", "NEW50", "FEST10", "WELCOME100", "FLAT200"],
}

BACKGROUND = {
    "delivery_delay": (6.0, [
        "my order of {item} is delayed by {days} days", "still waiting for my {item}, it was supposed to arrive {days} days ago",
        "delivery is late again, ordered {item} a week back", "why is my package stuck in transit for {days} days",
        "expected delivery date passed and no {item} yet", "courier keeps postponing delivery of my {item}",
        "{days} days late and the {item} hasn't shipped", "order shows out for delivery since {days} days",
        "very slow shipping, {item} took forever", "delivery date changed again for my {item}",
    ]),
    "refund_request": (4.0, [
        "I returned the {item} but refund of rs {amount} not received", "refund pending for {days} days after return pickup",
        "when will I get my money back for the cancelled {item}", "return picked up but refund still processing",
        "please process my refund of {amount} rupees", "cancelled the order and refund has not come to {pay}",
        "refund status not updated after {days} days", "still no refund for the returned {item}",
    ]),
    "login_problem": (4.0, [
        "can't log in to my account on {device}", "app keeps logging me out", "password reset link is not working",
        "login fails with invalid credentials even though password is correct", "unable to sign in after changing my password",
        "my account got locked after login attempts", "google sign in not working on {device}", "session expires every few minutes",
    ]),
    "app_slow": (4.0, [
        "app is very slow on my {device}", "pages take ages to load", "the {screen} loads so slowly",
        "app freezes for few seconds when scrolling", "everything is laggy since last week", "images in the {screen} load very slowly",
        "app is sluggish and hangs often", "slow performance on {device}, takes 10 seconds to open {screen}",
    ]),
    "search_issue": (3.0, [
        "search does not show relevant results for {item}", "search results are random and useless",
        "can't find {item} using search even though it exists", "filters in search results do not work",
        "searching for {item} shows unrelated products", "search bar autocomplete is broken",
    ]),
    "notification_spam": (2.0, [
        "too many promotional notifications every day", "please stop sending me so many push notifications",
        "getting spam notifications at night", "I turned off notifications but still receive them",
        "notification overload, 10 messages a day about sales",
    ]),
    "product_quality": (4.0, [
        "the {item} quality is poor, not as shown in pictures", "received a damaged {item}", "{item} stopped working after {days} days",
        "fabric of the {item} is very cheap", "the {item} looks used and scratched", "size of the {item} does not match the chart",
        "the {item} is fake, not original brand",
    ]),
    "customer_support": (3.0, [
        "customer care never picks up the phone", "chat support keeps giving copy paste answers",
        "raised a complaint {days} days ago, no response from support", "support agent disconnected the chat",
        "no proper help from customer service", "ticket closed without resolving my issue",
    ]),
    "positive_feedback": (6.0, [
        "great app, very easy to use", "love the deals on {item}", "fast delivery, got my {item} in {days} days",
        "excellent service and good prices", "very happy with the {item} I bought", "smooth shopping experience on {device}",
        "best shopping app, highly recommended", "good quality {item} at a fair price",
    ]),
    "ui_feedback": (3.0, [
        "the new design of the {screen} is confusing", "please add dark mode", "font is too small in the {screen}",
        "too many ads and banners on the {screen}", "hard to find the orders section in the new layout",
        "the menu icons are confusing after the redesign",
    ]),
    "account_settings": (2.0, [
        "unable to update my delivery address", "how do I change my phone number in the account",
        "saved addresses disappeared from my profile", "can't delete my old card from saved payments",
        "profile picture upload fails",
    ]),
}

# incident_id, label, type, onset_day, duration, peak_per_day, templates (or None = reuse background templates)
INCIDENTS = [
    ("INC-01", "payment_debited_no_order", "new", 25, 4, 14, None),
    ("INC-02", "app_crash_after_update", "new", 45, 4, 16, None),
    ("INC-03", "otp_not_received", "new", 68, 5, 10, None),
    ("INC-04", "delivery_delay", "surge", 78, 5, 14, None),
    ("INC-05", "coupon_code_failure", "new", 88, 4, 9, None),
    ("INC-06", "double_charge", "new", 97, 4, 8, None),
    ("INC-07", "cart_items_disappearing", "new", 112, 5, 10, None),
    ("INC-08", "refund_request", "surge", 121, 5, 11, None),
    ("INC-09", "tracking_page_error", "new", 131, 4, 9, None),
    ("INC-10", "wrong_item_delivered", "new", 140, 5, 8, None),
]
INCIDENT_TEMPLATES = {
    "payment_debited_no_order": [
        "{pay} payment successful but order not placed", "money debited from {pay} but no order created",
        "paid rs {amount} and checkout failed, amount deducted", "payment went through but nothing shows in my orders",
        "amount got cut from my account yet the order was never confirmed", "transaction completed but app says payment failed",
        "charged {amount} via {pay}, still no order id", "my bank shows the debit but there's no order",
    ],
    "app_crash_after_update": [
        "app crashes on launch after updating to {ver}", "since {ver} the app closes immediately when I open it",
        "app keeps crashing on {device} after the update", "updated the app and now it won't open at all",
        "constant force close after installing {ver}", "the app shuts down as soon as I tap the {screen}",
        "after update app crashes every time on {device}", "can't use the app, it quits right after the splash screen",
    ],
    "otp_not_received": [
        "OTP not received on my phone", "verification code never arrives so I can't log in",
        "not getting the one time password SMS", "waited 10 minutes, still no OTP", "resend OTP does nothing on {device}",
        "the login code sms is not coming", "no verification text message received for checkout",
    ],
    "coupon_code_failure": [
        "coupon {code} is not applying at checkout", "promo code shows invalid even though it's valid till next month",
        "discount code {code} fails with an error", "unable to apply any offer code in cart", "voucher {code} not working",
        "the offer code gets removed when I pay", "applied {code} but discount not reflected in total",
    ],
    "double_charge": [
        "I was charged twice for one order", "amount debited two times from {pay} for the same {item}",
        "double payment deducted for a single purchase of rs {amount}", "got billed twice, please refund the extra charge",
        "my card shows duplicate transactions of {amount}", "payment taken 2 times for one order",
    ],
    "cart_items_disappearing": [
        "items in my cart keep disappearing", "cart becomes empty every time I reopen the app",
        "added {item} to cart but it vanished", "my saved cart items got removed automatically",
        "cart resets to zero items after login", "products I put in the bag are gone when I come back",
    ],
    "tracking_page_error": [
        "track order page shows an error", "unable to track my {item}, page says something went wrong",
        "order tracking is not loading", "tracking link gives a blank screen", "can't see where my shipment is, tracking broken",
        "error 500 when I open order tracking",
    ],
    "wrong_item_delivered": [
        "received a different product instead of {item}", "ordered {item} but got something else",
        "wrong item delivered in my package", "the parcel had someone else's order", "got a {item} I never ordered",
        "delivered product does not match my order, wrong color and model",
    ],
}
PREFIX = ["", "", "", "hi, ", "hello team, ", "pls help ", "urgent: ", "again ", "seriously, ", "ugh "]
SUFFIX = ["", "", "", ".", "!", " pls fix", " very disappointed", " fix asap", " :(", " what is going on?", " thanks"]
SOURCES = ["app_review", "support_ticket", "social", "email"]
TZS = [timezone.utc, timezone(timedelta(hours=5, minutes=30)), timezone(timedelta(hours=-5))]


def render(rng: random.Random, template: str) -> str:
    text = template.format(**{k: rng.choice(v) for k, v in S.items()})
    text = rng.choice(PREFIX) + text + rng.choice(SUFFIX)
    if rng.random() < 0.15:
        text = text.capitalize()
    return text


def ramp(day_offset: int, duration: int, peak: float) -> float:
    shape = [0.35, 0.7, 1.0, 1.0, 0.8, 0.6, 0.5]
    return peak * shape[day_offset] if day_offset < min(duration, len(shape)) else 0.0


def split_of(day: int) -> str:
    return next(name for name, (a, b) in SPLITS.items() if a <= day < b)


def main(seed: int = 7) -> None:
    rng, nprng = random.Random(seed), np.random.default_rng(seed)
    sale_day = 95  # global volume surge, not an incident
    decoys = {(int(d), rng.choice(list(BACKGROUND))) for d in nprng.integers(10, N_DAYS, 8)}
    rows = []

    def emit(day: int, text: str, label: str, incident_id: str = "") -> None:
        sec = int(nprng.normal(14 * 3600, 4 * 3600)) % 86400  # daytime-heavy arrival
        ts = (START + timedelta(days=day, seconds=sec)).astimezone(rng.choice(TZS))
        rows.append([ts, text, label, incident_id])

    for day in range(N_DAYS):
        weekend = (START + timedelta(days=day)).weekday() >= 5
        for label, (rate, templates) in BACKGROUND.items():
            lam = rate * (1.6 if weekend and label == "delivery_delay" else 1.0) * (1.8 if day == sale_day else 1.0)
            if (day, label) in decoys:
                lam += 4
            for _ in range(nprng.poisson(lam)):
                emit(day, render(rng, rng.choice(templates)), label)
        for inc_id, label, kind, onset, dur, peak, _ in INCIDENTS:
            if onset <= day < onset + dur:
                templates = INCIDENT_TEMPLATES.get(label) or BACKGROUND[label][1]
                for _ in range(nprng.poisson(ramp(day - onset, dur, peak))):
                    emit(day, render(rng, rng.choice(templates)), label, inc_id)

    rows.sort(key=lambda r: r[0])
    out = ROOT / "data" / "sample_synthetic.csv"
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["message_id", "text", "timestamp", "source", "product", "issue_label", "incident_id"])
        for i, (ts, text, label, inc) in enumerate(rows):
            w.writerow([f"msg-{i:06d}", text, ts.isoformat(), rng.choice(SOURCES), "shopapp", label, inc])
    with (ROOT / "data" / "incidents.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["incident_id", "issue_label", "type", "incident_start_time", "incident_end_time", "split"])
        for inc_id, label, kind, onset, dur, _, _ in INCIDENTS:
            w.writerow([inc_id, label, kind, (START + timedelta(days=onset)).isoformat(),
                        (START + timedelta(days=onset + dur)).isoformat(), split_of(onset)])
    print(f"wrote {len(rows)} messages -> {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=7)
    main(ap.parse_args().seed)
