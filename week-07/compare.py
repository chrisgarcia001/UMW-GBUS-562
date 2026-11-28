"""Compare Claude models on the Ridgeway test orders.

Runs every row of ridgeway/test-cases.csv through orders.py on each model named
with --models, checks each result in code, appends one JSON line per case to
runs/compare.jsonl, and ends with a table of passes, cost and speed per model.

    python compare.py --models claude-sonnet-5 claude-haiku-5-5
    python compare.py --models claude-sonnet-5 --volume 8000

A case passes only if the order lines match expected_lines exactly (SKU and
quantity, in any order) and needs_person matches.
"""

import argparse
import csv
import json
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

import anthropic

from orders import parse_reply, read_order

HERE = Path(__file__).resolve().parent
CASES_FILE = HERE / "ridgeway" / "test-cases.csv"
PRICES_FILE = HERE / "prices.csv"
LOG_FILE = HERE / "runs" / "compare.jsonl"


def load_prices():
    """{model: (dollars per million input tokens, dollars per million output tokens)}"""
    with PRICES_FILE.open(newline="", encoding="utf-8") as f:
        return {r["model"]: (float(r["input_per_million"]), float(r["output_per_million"]))
                for r in csv.DictReader(f)}


def load_cases():
    with CASES_FILE.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def expected_lines(text):
    """'CT-16:2|LD-HC:2' -> Counter({('CT-16', 2): 1, ('LD-HC', 2): 1}); empty text -> no lines."""
    lines = Counter()
    for part in filter(None, (p.strip() for p in text.split("|"))):
        sku, qty = part.split(":")
        lines[(sku.strip(), int(qty))] += 1
    return lines


def check(reply_text, case):
    """Reasons the reply fails this case (empty list means PASS)."""
    reply = parse_reply(reply_text)
    if not isinstance(reply, dict):
        return ["reply is not a JSON object"]
    reasons = []

    raw_lines = reply.get("lines")
    got = Counter()
    if not isinstance(raw_lines, list):
        reasons.append('"lines" is missing or not a list')
    else:
        for line in raw_lines:
            qty = line.get("quantity") if isinstance(line, dict) else None
            # A whole-number quantity is accepted as 2 or 2.0; anything else (text, 1.5) is kept as is and won't match.
            if isinstance(qty, float) and qty.is_integer():
                qty = int(qty)
            sku = line.get("sku") if isinstance(line, dict) else None
            got[(sku, qty)] += 1
        want = expected_lines(case["expected_lines"])
        if got != want:
            fmt = lambda c: "|".join(f"{s}:{q}" for (s, q), n in sorted(c.items(), key=str) for _ in range(n)) or "(none)"
            reasons.append(f"lines {fmt(got)}, expected {fmt(want)}")

    want_person = case["needs_person"].strip().lower() == "yes"
    got_person = reply.get("needs_person")
    if not isinstance(got_person, bool):
        reasons.append(f"needs_person is {json.dumps(got_person)}, not true or false")
    elif got_person != want_person:
        reasons.append(f"needs_person {str(got_person).lower()}, expected {str(want_person).lower()}")
    return reasons


def main():
    parser = argparse.ArgumentParser(description="Compare Claude models on the Ridgeway test orders.")
    parser.add_argument("--models", nargs="+", required=True, help="one or more model names from prices.csv")
    parser.add_argument("--volume", type=int, default=6000, help="orders a month (default 6000)")
    args = parser.parse_args()

    # Stop before any Claude call if a model has no price.
    prices = load_prices()
    missing = [m for m in args.models if m not in prices]
    if missing:
        sys.exit(f"No price in prices.csv for: {', '.join(missing)}")
    cases = load_cases()

    LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
    summary = []
    with LOG_FILE.open("a", encoding="utf-8") as log:
        for model in args.models:
            print(f"\n{model}")
            in_price, out_price = prices[model]
            passed, costs, times = 0, [], []
            for case in cases:
                record = {
                    "timestamp": datetime.now().astimezone().isoformat(timespec="seconds"),
                    "model": model,
                    "case_id": case["id"],
                    "input": {"from": case["from"], "email": case["email"]},
                }
                try:
                    text, tokens_in, tokens_out, seconds, _ = read_order(case["from"], case["email"], model)
                except (anthropic.APIStatusError, anthropic.APIConnectionError) as e:
                    # No reply to check: a FAIL, left out of the cost and time averages.
                    reasons = [f"API error: {getattr(e, 'message', e)}"]
                    record.update(output=None, input_tokens=None, output_tokens=None, seconds=None)
                else:
                    reasons = check(text, case)
                    reply = parse_reply(text)
                    record.update(output=reply if reply is not None else text,
                                  input_tokens=tokens_in, output_tokens=tokens_out,
                                  seconds=round(seconds, 3))
                    costs.append((tokens_in * in_price + tokens_out * out_price) / 1_000_000)
                    times.append(seconds)
                result = "FAIL" if reasons else "PASS"
                passed += not reasons
                record["result"] = result
                log.write(json.dumps(record) + "\n")
                log.flush()
                print(f"  {case['id']}  {result}" + (f"  {'; '.join(reasons)}" if reasons else ""))
            avg_cost = sum(costs) / len(costs) if costs else None
            avg_time = sum(times) / len(times) if times else None
            summary.append((model, passed, len(cases), avg_cost, avg_time))

    print(f"\n{'Model':<20} {'Passed':>7} {'Avg cost/order':>15} {'Avg seconds':>12} {'Monthly cost':>13}")
    print(f"{'':<20} {'':>7} {'':>15} {'':>12} {f'({args.volume:,}/mo)':>13}")
    for model, passed, total, avg_cost, avg_time in summary:
        cost = f"${avg_cost:.5f}" if avg_cost is not None else "n/a"
        secs = f"{avg_time:.2f}" if avg_time is not None else "n/a"
        monthly = f"${avg_cost * args.volume:,.2f}" if avg_cost is not None else "n/a"
        print(f"{model:<20} {f'{passed}/{total}':>7} {cost:>15} {secs:>12} {monthly:>13}")
    print(f"\nLogged to {LOG_FILE.relative_to(HERE.parent)}")


if __name__ == "__main__":
    main()
