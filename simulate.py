#!/usr/bin/env python3
"""Run the Makerfield by-election vote simulation for ONE model via OpenRouter.

For each voter in data/voters.csv we make one API call: a constant (cacheable) system block
containing the shared briefing + voting instruction, then a user message with the voter's
persona and the full candidate list in a FRESH RANDOM ORDER (labelled A, B, C ...). The
model replies with a single letter, which we map back to the canonical candidate.

Results are appended to runs/votes_<model-slug>.csv after every successful call, so a run can be
interrupted (Ctrl-C) or die (out of credit) and resumed simply by re-running the same
command -- already-voted voter_ids are skipped.

Usage:
    export OPENROUTER_API_KEY=sk-or-...
    python3 simulate.py --model anthropic/claude-sonnet-4.6 --limit 25      # pilot
    python3 simulate.py --model anthropic/claude-sonnet-4.6                 # full run
"""

import argparse
import asyncio
import csv
import os
import re
import signal
import string
import sys
from datetime import datetime, timezone

import httpx

API_URL = "https://openrouter.ai/api/v1/chat/completions"
CONTEXT_PATH = "inputs/makerfield_byelection_context.md"
VOTERS_PATH = "data/voters.csv"
# New runs go here, NOT into data/, so they never touch the published vote files.
OUT_DIR = "runs"

ALLOWED_MODELS = [
    "openai/gpt-5.4-mini",
    "anthropic/claude-sonnet-4.6",
    "x-ai/grok-4.3",
    "google/gemini-3.1-flash-lite",
    "anthropic/claude-haiku-4.5",
    "deepseek/deepseek-v4-flash",
]

# Canonical candidates: (name_for_tally, full_ballot_description). Order here is the
# canonical reference order; it is shuffled per call before being shown to the model.
CANDIDATES = [
    ("Andy Burnham (Labour and Co-operative)",
     "Andy Burnham (Labour and Co-operative) - Mayor of Greater Manchester and former MP "
     "for Leigh. Campaigning on trust in politics, economic renewal, house building, youth "
     "provision and support for coalfield communities; his candidacy is widely linked to a "
     "possible leadership bid."),
    ("Robert Kenyon (Reform UK)",
     "Robert Kenyon (Reform UK) - Local plumber and Army reservist, runner-up in the seat "
     "in 2024 and a newly elected Wigan councillor. Campaigning on immigration, opposition "
     "to the national government and appeal to the area's strong Leave vote."),
    ("Michael Winstanley (Conservative)",
     "Michael Winstanley (Conservative) - Born locally and a former Wigan councillor and "
     "mayor. Campaigning on high-street regeneration, antisocial behaviour and completing "
     "the Westwood Link Road."),
    ("Jake Austin (Liberal Democrats)",
     "Jake Austin (Liberal Democrats) - Wigan-born councillor and former mayoral candidate. "
     "Campaigning on the cost of living, environmental protection and support for local "
     "businesses."),
    ("Sarah Wakefield (Green Party)",
     "Sarah Wakefield (Green Party) - Manchester city councillor and charity director, "
     "selected after the original candidate withdrew. Campaigning on flood control and "
     "restoring community assets."),
    ("Rebecca Shepherd (Restore Britain)",
     "Rebecca Shepherd (Restore Britain) - Local businesswoman, the party's first "
     "parliamentary candidate (Restore Britain was founded by former Reform MP Rupert "
     "Lowe). Campaigning on violence against women, antisocial behaviour, over-development, "
     "SEND provision and town-centre recovery."),
    ("Peter Ward (Rejoin EU)",
     "Peter Ward (Rejoin EU) - Barrister, standing on rejoining the EU and proportional "
     "representation."),
    ("Dan Clarke (Libertarian Party)",
     "Dan Clarke (Libertarian Party) - Standing on personal freedom and opposition to "
     "government overreach."),
    ("Ed Gemmell (Climate Party)",
     "Ed Gemmell (Climate Party) - Standing on climate action."),
    ("Alan \"Howlin\" Laud Hope (Official Monster Raving Loony Party)",
     "Alan \"Howlin\" Laud Hope (Official Monster Raving Loony Party)."),
    ("Jonathan Harvey (Count Binface)",
     "Jonathan Harvey, standing as Count Binface (novelty platform including capping a 99 "
     "Flake at 99p)."),
    ("Paul Gould (Independent)", "Paul Gould (Independent)."),
    ("Robert Pownall (Independent)", "Robert Pownall (Independent)."),
    ("John Dyer (Independent)", "John Dyer (Independent)."),
]

VOTE_INSTRUCTION = (
    "\n\n---\n"
    "You are about to be shown a short description of who you are and the full list of "
    "candidates on the ballot. Decide who you would actually vote for, voting as this "
    "person realistically would (including the option of voting for smaller parties or not "
    "having a strong view). Reply with ONLY the single capital letter of your chosen "
    "candidate (for example: B). Do not add any other words, punctuation or explanation."
)

CSV_FIELDS = [
    "voter_id", "model", "chosen_letter", "chosen_candidate",
    "candidate_order", "raw_response", "timestamp",
    "prompt_tokens", "completion_tokens", "reasoning_tokens", "cached_tokens", "cost",
]

MAX_RETRIES = 5
LETTERS = string.ascii_uppercase


class FatalError(Exception):
    """Unrecoverable: stop the whole run (bad key / out of credit)."""


def load_dotenv(path: str = ".env") -> None:
    """Minimal .env loader (no dependency). Lines like KEY=value; existing env wins."""
    if not os.path.exists(path):
        return
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, value = line.partition("=")
            key, value = key.strip(), value.strip().strip('"').strip("'")
            if key and key not in os.environ:
                os.environ[key] = value


def slugify(model: str) -> str:
    return model.replace("/", "-").replace(".", "-")


def load_system_text() -> str:
    with open(CONTEXT_PATH, encoding="utf-8") as f:
        return f.read().strip() + VOTE_INSTRUCTION


def load_voters():
    with open(VOTERS_PATH, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load_done_ids(path: str):
    done = set()
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for row in csv.DictReader(f):
                done.add(row["voter_id"])
    return done


def build_user_message(persona: str, rng) -> tuple[str, list]:
    """Shuffle candidates, render the ballot. Returns (message_text, order) where
    order[i] is the canonical name shown as letter i (A=0, B=1, ...)."""
    order = list(range(len(CANDIDATES)))
    rng.shuffle(order)
    lines = []
    names_in_order = []
    for pos, cand_idx in enumerate(order):
        name, desc = CANDIDATES[cand_idx]
        lines.append(f"{LETTERS[pos]}) {desc}")
        names_in_order.append(name)
    msg = (
        f"{persona}\n\n"
        "The candidates on the ballot paper are:\n\n"
        + "\n\n".join(lines)
        + "\n\nWho do you vote for? Reply with only the single letter."
    )
    return msg, names_in_order


def parse_letter(text: str, n: int):
    """Return (letter, index) for the first valid A..letter(n) in text, else (None, None).

    Only a STANDALONE letter counts (not one embedded in a word like the 'h' in "the"),
    which is robust for the short single-letter replies we ask for while ignoring stray
    prose. Returns None rather than guessing if no standalone in-range letter is found."""
    if not text:
        return None, None
    valid = set(LETTERS[:n])
    for m in re.finditer(r"(?<![A-Za-z])([A-Za-z])(?![A-Za-z])", text):
        ch = m.group(1).upper()
        if ch in valid:
            return ch, LETTERS.index(ch)
    return None, None


async def call_model(client, model, system_text, user_msg, temperature,
                     max_tokens, reasoning_effort):
    """Single request with retry/backoff. Raises FatalError on 401/402."""
    body = {
        "model": model,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "usage": {"include": True},   # return token/cost accounting (incl. cache details)
        "messages": [
            {"role": "system", "content": [
                {"type": "text", "text": system_text,
                 "cache_control": {"type": "ephemeral"}},
            ]},
            {"role": "user", "content": user_msg},
        ],
    }
    # Reasoning models (GPT-5 / Claude / Gemini thinking) spend OUTPUT tokens on reasoning,
    # which dominates cost for a one-letter vote. The published runs all used 'minimal';
    # 'off' leaves the reasoning field out of the request altogether.
    if reasoning_effort != "off":
        body["reasoning"] = {"effort": reasoning_effort}
    delay = 2.0
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            r = await client.post(API_URL, json=body)
        except (httpx.TransportError, httpx.TimeoutException) as e:
            if attempt == MAX_RETRIES:
                raise
            await asyncio.sleep(delay)
            delay = min(delay * 2, 30)
            continue

        if r.status_code in (401, 402):
            raise FatalError(f"HTTP {r.status_code}: {r.text[:300]}")
        if r.status_code == 200:
            data = r.json()
            # OpenRouter can return an error object with a 200 in some edge cases.
            if "error" in data and not data.get("choices"):
                msg = str(data["error"])
                code = str(data["error"].get("code", "")) if isinstance(data["error"], dict) else ""
                if code in ("401", "402"):
                    raise FatalError(msg)
                raise RuntimeError(msg)
            content = data["choices"][0]["message"]["content"]
            # Reasoning models occasionally return an empty completion (all budget spent on
            # reasoning). Treat that as transient and retry rather than recording a blank.
            if not (content or "").strip() and attempt < MAX_RETRIES:
                await asyncio.sleep(delay)
                delay = min(delay * 2, 30)
                continue
            return content, data.get("usage", {})
        if r.status_code == 429 or r.status_code >= 500:
            if attempt == MAX_RETRIES:
                raise RuntimeError(f"HTTP {r.status_code} after {MAX_RETRIES} tries: {r.text[:200]}")
            await asyncio.sleep(delay)
            delay = min(delay * 2, 30)
            continue
        # Other 4xx: not retryable.
        raise RuntimeError(f"HTTP {r.status_code}: {r.text[:300]}")


async def main():
    ap = argparse.ArgumentParser(description="Run Makerfield vote simulation for one model.")
    ap.add_argument("--model", required=True, help=f"One of: {', '.join(ALLOWED_MODELS)}")
    ap.add_argument("--limit", type=int, default=None,
                    help="Process at most N not-yet-voted voters (for piloting).")
    ap.add_argument("--concurrency", type=int, default=8, help="Max concurrent requests.")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--max-tokens", type=int, default=2000,
                    help="Output token cap. Must cover reasoning tokens on thinking "
                         "models (GPT-5 minimum is 16; default 2000 leaves headroom).")
    ap.add_argument("--reasoning-effort", default="minimal",
                    choices=["off", "minimal", "low", "medium", "high"],
                    help="Reasoning effort (default: minimal, as used in the paper). "
                         "'off' omits the reasoning field and is cheaper, but it is a "
                         "different setting from the published runs.")
    ap.add_argument("--seed", type=int, default=None,
                    help="Optional seed for candidate-order shuffling (default: random).")
    args = ap.parse_args()

    if args.model not in ALLOWED_MODELS:
        sys.exit(f"--model must be one of: {', '.join(ALLOWED_MODELS)}")

    load_dotenv()
    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        sys.exit("Set OPENROUTER_API_KEY in the environment or in a .env file.")

    import random
    rng = random.Random(args.seed)  # seed=None -> non-deterministic shuffles

    system_text = load_system_text()
    voters = load_voters()
    os.makedirs(OUT_DIR, exist_ok=True)
    out_path = os.path.join(OUT_DIR, f"votes_{slugify(args.model)}.csv")
    done = load_done_ids(out_path)

    pending = [v for v in voters if v["voter_id"] not in done]
    if args.limit is not None:
        pending = pending[: args.limit]

    print(f"Model: {args.model}")
    print(f"Total voters: {len(voters):,} | already done: {len(done):,} | "
          f"to process now: {len(pending):,}")
    if not pending:
        print("Nothing to do.")
        return

    new_file = not os.path.exists(out_path)
    # Resume into an existing file using ITS header (older files predate the usage columns);
    # extra usage keys are dropped for those. New files get the full current schema.
    if new_file:
        fieldnames = CSV_FIELDS
    else:
        with open(out_path, encoding="utf-8") as f:
            fieldnames = next(csv.reader(f))
    out_f = open(out_path, "a", newline="", encoding="utf-8")
    writer = csv.DictWriter(out_f, fieldnames=fieldnames, extrasaction="ignore")
    if new_file:
        writer.writeheader()
        out_f.flush()

    write_lock = asyncio.Lock()
    stop = asyncio.Event()
    counters = {"ok": 0, "unparsed": 0, "errors": 0, "cost": 0.0}
    fatal_msg = {"text": None}

    # Ctrl-C: ask workers to stop after their current request.
    loop = asyncio.get_running_loop()
    try:
        loop.add_signal_handler(signal.SIGINT, stop.set)
    except NotImplementedError:
        pass  # not available on some platforms

    queue: asyncio.Queue = asyncio.Queue()
    for v in pending:
        queue.put_nowait(v)

    sem = asyncio.Semaphore(args.concurrency)
    timeout = httpx.Timeout(60.0, connect=15.0)
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "HTTP-Referer": "https://localhost/makerfield-sim",
        "X-Title": "Makerfield By-Election Simulation",
    }

    async def worker(client):
        while not stop.is_set():
            try:
                voter = queue.get_nowait()
            except asyncio.QueueEmpty:
                return
            async with sem:
                if stop.is_set():
                    return
                user_msg, order = build_user_message(voter["persona_text"], rng)
                try:
                    raw, usage = await call_model(client, args.model, system_text,
                                                  user_msg, args.temperature,
                                                  args.max_tokens, args.reasoning_effort)
                except FatalError as e:
                    fatal_msg["text"] = str(e)
                    stop.set()
                    return
                except Exception as e:
                    counters["errors"] += 1
                    print(f"  voter {voter['voter_id']}: error: {e}", file=sys.stderr)
                    continue

                letter, idx = parse_letter(raw, len(CANDIDATES))
                chosen = order[idx] if idx is not None else ""
                if idx is None:
                    counters["unparsed"] += 1
                else:
                    counters["ok"] += 1

                pd = usage.get("prompt_tokens_details") or {}
                cd = usage.get("completion_tokens_details") or {}
                counters["cost"] += usage.get("cost") or 0.0
                row = {
                    "voter_id": voter["voter_id"],
                    "model": args.model,
                    "chosen_letter": letter or "",
                    "chosen_candidate": chosen,
                    "candidate_order": "|".join(order),
                    "raw_response": (raw or "").replace("\n", " ").strip(),
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "prompt_tokens": usage.get("prompt_tokens", ""),
                    "completion_tokens": usage.get("completion_tokens", ""),
                    "reasoning_tokens": cd.get("reasoning_tokens", ""),
                    "cached_tokens": pd.get("cached_tokens", ""),
                    "cost": usage.get("cost", ""),
                }
                async with write_lock:
                    writer.writerow(row)
                    out_f.flush()
                total = counters["ok"] + counters["unparsed"]
                if total % 50 == 0:
                    print(f"  ...{total:,} voted (ok={counters['ok']:,} "
                          f"unparsed={counters['unparsed']:,} errors={counters['errors']:,})")

    try:
        async with httpx.AsyncClient(timeout=timeout, headers=headers) as client:
            await asyncio.gather(*[worker(client) for _ in range(args.concurrency)])
    finally:
        out_f.flush()
        out_f.close()

    saved = counters["ok"] + counters["unparsed"]
    cost = counters["cost"]
    avg = (f", ~${cost / saved:.5f}/vote -> ~${cost / saved * len(voters):,.0f} for a full run"
           if saved and cost else "")
    print(f"\nDone this run: {saved:,} votes saved to {out_path} "
          f"(ok={counters['ok']:,}, unparsed={counters['unparsed']:,}, "
          f"errors={counters['errors']:,}).")
    print(f"Spend this run: ${cost:.4f}{avg}.")
    if fatal_msg["text"]:
        print(f"\nSTOPPED EARLY (fatal): {fatal_msg['text']}")
        print(f"Fix the issue, then resume with the same command:")
        print(f"  python3 simulate.py --model {args.model}"
              + (f" --limit {args.limit}" if args.limit else ""))
        sys.exit(2)
    if stop.is_set():
        print("\nInterrupted. Re-run the same command to resume from where you stopped.")


if __name__ == "__main__":
    asyncio.run(main())
