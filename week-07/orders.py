"""Ridgeway order reader.

Sends a customer's email address and email text to Claude. The system prompt is
ridgeway/order-prompt.txt, followed by ridgeway/catalog.csv and
ridgeway/standing-orders.csv. Prints Claude's JSON reply, then the input tokens,
the output tokens, and how many seconds the call took.

    python orders.py --from orders@blueherondiner.example --email "Just send our usual order."
    python orders.py --from ... --email "..." --model claude-opus-5-5
"""

import argparse
import json
import sys
import time
from pathlib import Path

import anthropic

HERE = Path(__file__).resolve().parent
DATA = HERE / "ridgeway"
PROMPT_FILE = DATA / "order-prompt.txt"
CATALOG_FILE = DATA / "catalog.csv"
STANDING_FILE = DATA / "standing-orders.csv"
# API-Key.txt lives in the folder that contains the repository (never inside it).
API_KEY_FILE = HERE.parent.parent / "API-Key.txt"

DEFAULT_MODEL = "claude-sonnet-5"
MAX_TOKENS = 16000


def build_system_prompt():
    """The order prompt, then the catalog, then the standing orders."""
    return "\n\n".join([
        PROMPT_FILE.read_text(encoding="utf-8").strip(),
        "catalog.csv:\n" + CATALOG_FILE.read_text(encoding="utf-8").strip(),
        "standing-orders.csv:\n" + STANDING_FILE.read_text(encoding="utf-8").strip(),
    ])


def read_order(sender, email, model=DEFAULT_MODEL):
    """Send one email to Claude. Returns (reply text, input tokens, output tokens, seconds, stop reason)."""
    client = anthropic.Anthropic(api_key=API_KEY_FILE.read_text(encoding="utf-8").strip())
    start = time.perf_counter()
    response = client.messages.create(
        model=model,
        max_tokens=MAX_TOKENS,
        system=build_system_prompt(),
        messages=[{"role": "user", "content": f"From: {sender}\n\n{email}"}],
    )
    seconds = time.perf_counter() - start
    text = "".join(b.text for b in response.content if b.type == "text")
    return text, response.usage.input_tokens, response.usage.output_tokens, seconds, response.stop_reason


def parse_reply(text):
    """The reply as a Python object if it is JSON (a ```json fence is allowed); None if it isn't."""
    body = text.strip()
    if body.startswith("```"):
        body = body.split("\n", 1)[1] if "\n" in body else ""
        body = body.rsplit("```", 1)[0]
    try:
        return json.loads(body)
    except json.JSONDecodeError:
        return None


def pretty_json(text):
    """Pretty-print the reply if it is JSON; otherwise return it unchanged."""
    reply = parse_reply(text)
    return text if reply is None else json.dumps(reply, indent=2)


def main():
    parser = argparse.ArgumentParser(description="Turn a customer's order email into order lines with Claude.")
    parser.add_argument("--from", dest="sender", required=True, help="the customer's email address")
    parser.add_argument("--email", required=True, help="the text of the customer's email")
    parser.add_argument("--model", default=DEFAULT_MODEL, help=f"Claude model (default {DEFAULT_MODEL})")
    args = parser.parse_args()

    try:
        text, tokens_in, tokens_out, seconds, stop = read_order(args.sender, args.email, args.model)
    except anthropic.APIStatusError as e:
        sys.exit(f"API error ({e.status_code}): {e.message}")
    except anthropic.APIConnectionError:
        sys.exit("Could not reach the Claude API. Check your internet connection.")

    if stop not in ("end_turn", "stop_sequence"):
        print(f"(Claude stopped early: {stop})", file=sys.stderr)
    shown = pretty_json(text)
    if shown is text and text.strip():
        print("(The reply below is not valid JSON.)", file=sys.stderr)
    print(shown)
    print()
    print(f"Input tokens:  {tokens_in}")
    print(f"Output tokens: {tokens_out}")
    print(f"Seconds:       {seconds:.2f}")


if __name__ == "__main__":
    main()
