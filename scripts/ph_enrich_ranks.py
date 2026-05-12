#!/usr/bin/env python3
"""
PH Rank Enrichment — fetches dailyRank, weeklyRank, monthlyRank, yearlyRank
for all existing posts using GraphQL alias batching + multi-token parallelism.

Rate limit: 6250 complexity pts / 15 min — per application (each token = separate budget).
With N tokens you get N × 6250 capacity → N× throughput.

Strategy:
  - Load all post IDs from existing CSVs (no re-pagination needed)
  - Split work across N workers, one token per worker
  - Each worker batches 50 post(id) lookups per GraphQL request via aliases
  - ~5,774 total batches for all 288k posts

Speed estimate:
  1 token  →  ~50 min
  2 tokens →  ~25 min
  4 tokens →  ~13 min

Setup — add tokens to .env:
  PRODUCT_HUNT_API_TOKEN=token1
  PRODUCT_HUNT_API_TOKEN_2=token2
  PRODUCT_HUNT_API_TOKEN_3=token3
  PRODUCT_HUNT_API_TOKEN_4=token4

Usage:
  python ph_enrich_ranks.py                      # all quarters, auto-detect tokens
  python ph_enrich_ranks.py --label 2019_Q1      # single quarter
  python ph_enrich_ranks.py --limit 200          # test mode
  python ph_enrich_ranks.py --workers 4          # force worker count
"""

import sys
import subprocess
import argparse
import csv
import time
import os
import logging
from pathlib import Path
from collections import deque
from threading import Thread, Lock
from queue import Queue, Empty

for pkg in ("requests", "python-dotenv"):
    try:
        __import__(pkg.replace("-", "_"))
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", pkg, "-q"])

import requests
from dotenv import load_dotenv

load_dotenv()

# ── CLI ───────────────────────────────────────────────────────────────────────
_parser = argparse.ArgumentParser(description="Enrich PH posts with rank fields")
_parser.add_argument("--label",   type=str, default=None,
                     help="Single quarter label e.g. 2019_Q1 (default: all quarters)")
_parser.add_argument("--limit",   type=int, default=None,
                     help="Process only first N posts per label (test mode)")
_parser.add_argument("--batch",   type=int, default=50,
                     help="Posts per GraphQL batch (default: 50)")
_parser.add_argument("--workers", type=int, default=None,
                     help="Number of parallel workers (default: auto = number of tokens found)")
ARGS = _parser.parse_args()

# ── Load tokens ───────────────────────────────────────────────────────────────
def _load_tokens() -> list:
    tokens = []
    # Primary token
    t = os.getenv("PRODUCT_HUNT_API_TOKEN", "").strip()
    if t:
        tokens.append(t)
    # Additional tokens: PRODUCT_HUNT_API_TOKEN_2, _3, _4, ...
    i = 2
    while True:
        t = os.getenv(f"PRODUCT_HUNT_API_TOKEN_{i}", "").strip()
        if not t:
            break
        tokens.append(t)
        i += 1
    return tokens

TOKENS = _load_tokens()
if not TOKENS:
    raise SystemExit("ERROR: PRODUCT_HUNT_API_TOKEN not found in .env")

N_WORKERS = ARGS.workers or len(TOKENS)

# ── Config ────────────────────────────────────────────────────────────────────
ENDPOINT  = "https://api.producthunt.com/v2/api/graphql"

POSTS_DIR  = Path("data/producthunt/posts")
RANKS_DIR  = Path("data/producthunt/ranks")
RANKS_DIR.mkdir(parents=True, exist_ok=True)

MIN_DELAY             = 0.5    # seconds between requests per worker
RATE_LIMIT_MAX        = 6250
RATE_LIMIT_WINDOW     = 15 * 60
RATE_LIMIT_BUFFER     = 500
COMPLEXITY_PER_POST   = 3      # conservative estimate for post(id) + 5 fields

OUTPUT_FIELDS = ["id", "slug", "dailyRank", "weeklyRank", "monthlyRank", "yearlyRank"]

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    handlers=[logging.StreamHandler()],
)
log = logging.getLogger(__name__)


# ── Per-token rate limiter ────────────────────────────────────────────────────

class TokenBucket:
    """Rolling-window complexity tracker for one API token."""

    def __init__(self, token: str, idx: int):
        self.token   = token
        self.idx     = idx
        self.headers = {
            "Authorization": f"Bearer {token}",
            "Content-Type":  "application/json",
            "Accept":        "application/json",
        }
        self._log  : deque = deque()
        self._lock : Lock  = Lock()

    def used(self) -> int:
        cutoff = time.time() - RATE_LIMIT_WINDOW
        with self._lock:
            return sum(p for t, p in self._log if t >= cutoff)

    def track(self, points: int):
        with self._lock:
            self._log.append((time.time(), points))
            cutoff = time.time() - RATE_LIMIT_WINDOW
            while self._log and self._log[0][0] < cutoff:
                self._log.popleft()

    def wait_if_needed(self, points: int):
        while self.used() + points > RATE_LIMIT_MAX - RATE_LIMIT_BUFFER:
            log.warning(f"  [T{self.idx}] Rate limit approaching — sleeping 60s")
            time.sleep(60)


# ── GraphQL helpers ───────────────────────────────────────────────────────────

def build_batch_query(id_slug_pairs: list) -> str:
    parts = []
    for i, (post_id, _slug) in enumerate(id_slug_pairs):
        parts.append(
            f'  p{i}: post(id: "{post_id}") {{\n'
            f'    id\n'
            f'    dailyRank\n'
            f'    weeklyRank\n'
            f'    monthlyRank\n'
            f'    yearlyRank\n'
            f'  }}'
        )
    return "query {\n" + "\n".join(parts) + "\n}"


def fetch_batch(bucket: TokenBucket, id_slug_pairs: list, retries: int = 3) -> dict:
    complexity = len(id_slug_pairs) * COMPLEXITY_PER_POST
    bucket.wait_if_needed(complexity)
    query = build_batch_query(id_slug_pairs)

    for attempt in range(retries + 1):
        try:
            resp = requests.post(
                ENDPOINT,
                headers=bucket.headers,
                json={"query": query},
                timeout=30,
            )
            if resp.status_code == 429:
                log.warning(f"  [T{bucket.idx}] 429 — sleeping 15 min")
                time.sleep(15 * 60)
                continue
            if resp.status_code != 200:
                log.warning(f"  [T{bucket.idx}] HTTP {resp.status_code} attempt {attempt+1}")
                if attempt < retries:
                    time.sleep(10 * (attempt + 1))
                    continue
                return {}

            data = resp.json()
            if "errors" in data:
                log.warning(f"  [T{bucket.idx}] GraphQL errors: {data['errors']}")

            bucket.track(complexity)

            result = {}
            for node in (data.get("data") or {}).values():
                if node:
                    result[node["id"]] = {
                        "dailyRank":   node.get("dailyRank"),
                        "weeklyRank":  node.get("weeklyRank"),
                        "monthlyRank": node.get("monthlyRank"),
                        "yearlyRank":  node.get("yearlyRank"),
                    }
            return result

        except Exception as e:
            log.warning(f"  [T{bucket.idx}] Error attempt {attempt+1}: {e}")
            if attempt < retries:
                time.sleep(10 * (attempt + 1))

    return {}


# ── CSV helpers ───────────────────────────────────────────────────────────────

def load_all_pending(labels: list) -> list:
    """Return list of (label, post_id, slug) for featured posts not yet enriched."""
    pending = []
    for label in labels:
        posts_path = POSTS_DIR / f"ph_posts_{label}.csv"
        if not posts_path.exists():
            log.warning(f"Posts file not found: {posts_path}")
            continue

        with open(posts_path, newline="", encoding="utf-8") as f:
            # Only featured posts — confirmed to be the only ones with rank data
            all_pairs = [
                (r["id"], r.get("slug", ""))
                for r in csv.DictReader(f)
                if r.get("id") and r.get("featuredAt", "").strip()
            ]

        if ARGS.limit:
            all_pairs = all_pairs[:ARGS.limit]

        # Load already-enriched IDs
        done_ids = set()
        ranks_path = RANKS_DIR / f"ph_ranks_{label}.csv"
        if ranks_path.exists():
            with open(ranks_path, newline="", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                if "id" in (reader.fieldnames or []):
                    done_ids = {row["id"] for row in reader}

        remaining = [(label, pid, slug) for pid, slug in all_pairs if pid not in done_ids]
        log.info(f"  {label}: {len(all_pairs)} featured, {len(done_ids)} done, {len(remaining)} remaining")
        pending.extend(remaining)

    return pending


_write_lock = Lock()
_first_write: dict = {}   # label -> bool

def flush(label: str, rows: list):
    global _first_write
    with _write_lock:
        first = _first_write.get(label, not (RANKS_DIR / f"ph_ranks_{label}.csv").exists())
        mode = "w" if first else "a"
        with open(RANKS_DIR / f"ph_ranks_{label}.csv", mode, newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=OUTPUT_FIELDS)
            if first:
                w.writeheader()
            w.writerows(rows)
        _first_write[label] = False


# ── Worker ────────────────────────────────────────────────────────────────────

def worker(worker_id: int, bucket: TokenBucket, work_q: Queue, done_counter: list, total: int):
    batch_size = ARGS.batch
    buffer_by_label: dict = {}

    while True:
        batch_items = []
        try:
            while len(batch_items) < batch_size:
                batch_items.append(work_q.get(timeout=2))
        except Empty:
            pass

        if not batch_items:
            break

        # Group by label (usually all same label, but handles edge cases)
        by_label: dict = {}
        for label, pid, slug in batch_items:
            by_label.setdefault(label, []).append((pid, slug))

        for label, pairs in by_label.items():
            ranks = fetch_batch(bucket, pairs)
            rows = []
            for pid, slug in pairs:
                r = ranks.get(pid, {})
                rows.append({
                    "id":          pid,
                    "slug":        slug,
                    "dailyRank":   r.get("dailyRank",   ""),
                    "weeklyRank":  r.get("weeklyRank",  ""),
                    "monthlyRank": r.get("monthlyRank", ""),
                    "yearlyRank":  r.get("yearlyRank",  ""),
                })
            flush(label, rows)

        done_counter[0] += len(batch_items)
        for _ in batch_items:
            work_q.task_done()

        if done_counter[0] % 500 < batch_size or done_counter[0] >= total:
            log.info(f"  [W{worker_id}/T{bucket.idx}] [{done_counter[0]:>6}/{total}]  "
                     f"token_complexity={bucket.used()}")

        time.sleep(MIN_DELAY)


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    if ARGS.label:
        labels = [ARGS.label]
    else:
        labels = sorted(
            p.stem.replace("ph_posts_", "")
            for p in POSTS_DIR.glob("ph_posts_*.csv")
        )

    log.info(f"Tokens found    : {len(TOKENS)}")
    log.info(f"Workers         : {N_WORKERS}")
    log.info(f"Batch size      : {ARGS.batch} posts/request")
    log.info(f"Labels          : {labels}")
    if ARGS.limit:
        log.info(f"Test mode       : first {ARGS.limit} posts per label")
    log.info("")

    pending = load_all_pending(labels)
    if not pending:
        log.info("All posts already enriched. Nothing to do.")
        return

    total = len(pending)
    log.info(f"Total pending   : {total}")
    log.info(f"Est. time       : ~{total / ARGS.batch * MIN_DELAY / N_WORKERS / 60:.0f} min")
    log.info("")

    # Build token buckets — round-robin assignment
    buckets = [TokenBucket(TOKENS[i % len(TOKENS)], i) for i in range(N_WORKERS)]

    work_q = Queue()
    for item in pending:
        work_q.put(item)

    done_counter = [0]
    t_start = time.time()

    threads = [
        Thread(target=worker, args=(i, buckets[i], work_q, done_counter, total), daemon=True)
        for i in range(N_WORKERS)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    elapsed = time.time() - t_start
    log.info("")
    log.info(f"Done. {total} posts enriched in {elapsed/60:.1f} min")
    log.info(f"Output: {RANKS_DIR}/")


if __name__ == "__main__":
    main()
