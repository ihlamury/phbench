#!/usr/bin/env python3
"""
PH Comment Enrichment — fetches all comments for featured posts.

Scope: featured posts only (featuredAt IS NOT NULL). Non-featured posts have
minimal engagement and are not relevant to SPV analysis.

Rate limit: 6250 complexity pts / 15 min per API token, ~42 pts per comment page (empirically measured).
Multiple tokens multiply throughput — add to .env as PRODUCT_HUNT_API_TOKEN_2, _3, etc.

Speed estimate (featured posts only — ~64,600 posts, ~96,000 API calls):
  1 token  →  ~39 hrs
  2 tokens →  ~19 hrs
  4 tokens →  ~10 hrs

Setup:
  PRODUCT_HUNT_API_TOKEN=token1
  PRODUCT_HUNT_API_TOKEN_2=token2
  PRODUCT_HUNT_API_TOKEN_3=token3
  PRODUCT_HUNT_API_TOKEN_4=token4

Usage:
  python ph_enrich_comments.py                    # all quarters
  python ph_enrich_comments.py --label 2019_Q1    # single quarter
  python ph_enrich_comments.py --label 2019_Q1 --limit 10  # test mode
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
_parser = argparse.ArgumentParser(description="Enrich featured PH posts with comments")
_parser.add_argument("--label",   type=str, default=None,
                     help="Single quarter label e.g. 2019_Q1 (default: all quarters)")
_parser.add_argument("--limit",   type=int, default=None,
                     help="Process only first N posts per label (test mode)")
_parser.add_argument("--workers",   type=int, default=None,
                     help="Parallel workers (default: auto = number of tokens found)")
_parser.add_argument("--min-votes", type=int, default=0,
                     help="Only fetch comments for posts with votesCount >= N (default: 0 = all)")
ARGS = _parser.parse_args()

# ── Load tokens ───────────────────────────────────────────────────────────────
def _load_tokens() -> list:
    tokens = []
    t = os.getenv("PRODUCT_HUNT_API_TOKEN", "").strip()
    if t:
        tokens.append(t)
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

POSTS_DIR    = Path("data/producthunt/posts")
COMMENTS_DIR = Path("data/producthunt/comments")
COMMENTS_DIR.mkdir(parents=True, exist_ok=True)

MIN_DELAY          = 2.0     # seconds between requests per worker (floor)
RATE_LIMIT_MAX     = 6250
RATE_LIMIT_WINDOW  = 15 * 60
RATE_LIMIT_BUFFER  = 500
COMMENT_COMPLEXITY = 42     # pts per comment page — empirically derived (6250/150 calls)
SAVE_INTERVAL      = 500     # flush every N comment rows

COMMENT_FIELDS = [
    "id", "post_id", "body", "createdAt", "votesCount",
    "user_id", "user_name", "user_followersCount",
    "user_profileImage", "user_websiteUrl", "user_twitterUsername",
]

COMMENTS_QUERY = """
query GetComments($postId: ID!, $after: String) {
  post(id: $postId) {
    comments(first: 20, after: $after, order: VOTES_COUNT) {
      pageInfo { hasNextPage endCursor }
      edges {
        node {
          id
          body
          createdAt
          votesCount
          user {
            id
            name
            followersCount
            profileImage
            websiteUrl
            twitterUsername
          }
        }
      }
    }
  }
}
"""

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    handlers=[logging.StreamHandler()],
)
log = logging.getLogger(__name__)


# ── Per-token rate limiter ────────────────────────────────────────────────────

class TokenBucket:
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


# ── GraphQL comment fetcher ───────────────────────────────────────────────────

def fetch_comments(bucket: TokenBucket, post_id: str) -> list:
    """Paginate through ALL comments for a post. Returns list of comment dicts."""
    comments = []
    cursor   = None

    while True:
        bucket.wait_if_needed(COMMENT_COMPLEXITY)
        time.sleep(MIN_DELAY)

        try:
            resp = requests.post(
                ENDPOINT,
                headers=bucket.headers,
                json={"query": COMMENTS_QUERY, "variables": {"postId": post_id, "after": cursor}},
                timeout=30,
            )

            if resp.status_code == 429:
                with bucket._lock:
                    sleep_s = max(60, (bucket._log[0][0] + RATE_LIMIT_WINDOW) - time.time() + 5) if bucket._log else 60
                log.warning(f"  [T{bucket.idx}] 429 — sleeping {sleep_s:.0f}s (until window clears)")
                time.sleep(sleep_s)
                continue

            if resp.status_code != 200:
                log.warning(f"  [T{bucket.idx}] HTTP {resp.status_code} for post {post_id}")
                break

            data = resp.json()
            actual_complexity = (data.get("extensions") or {}).get("complexity", COMMENT_COMPLEXITY)
            bucket.track(actual_complexity)

            post_data = (data.get("data") or {}).get("post")
            if not post_data:
                break

            comments_obj = post_data.get("comments") or {}
            for edge in comments_obj.get("edges", []):
                node = edge["node"]
                user = node.get("user") or {}
                comments.append({
                    "id":                   node["id"],
                    "post_id":              post_id,
                    "body":                 (node.get("body") or "").replace("\n", " "),
                    "createdAt":            node.get("createdAt", ""),
                    "votesCount":           node.get("votesCount", 0),
                    "user_id":              user.get("id", ""),
                    "user_name":            user.get("name", ""),
                    "user_followersCount":  user.get("followersCount", 0),
                    "user_profileImage":    user.get("profileImage", ""),
                    "user_websiteUrl":      user.get("websiteUrl", ""),
                    "user_twitterUsername": user.get("twitterUsername", ""),
                })

            page_info = comments_obj.get("pageInfo", {})
            if not page_info.get("hasNextPage"):
                break
            cursor = page_info.get("endCursor")

        except Exception as e:
            log.warning(f"  [T{bucket.idx}] Error fetching post {post_id}: {e}")
            break

    return comments


# ── CSV helpers ───────────────────────────────────────────────────────────────

def load_all_pending(labels: list) -> list:
    """Return list of (label, post_id) for featured posts not yet enriched."""
    pending = []
    for label in labels:
        posts_path = POSTS_DIR / f"ph_posts_{label}.csv"
        if not posts_path.exists():
            log.warning(f"Posts file not found: {posts_path}")
            continue

        with open(posts_path, newline="", encoding="utf-8") as f:
            featured = [
                r["id"] for r in csv.DictReader(f)
                if r.get("id") and r.get("featuredAt", "").strip()
                and int(r.get("votesCount") or 0) >= ARGS.min_votes
            ]

        if ARGS.limit:
            featured = featured[:ARGS.limit]

        # Resume: skip post_ids already written
        done_ids = set()
        comments_path = COMMENTS_DIR / f"ph_comments_{label}.csv"
        if comments_path.exists():
            for attempt in range(3):
                try:
                    with open(comments_path, newline="", encoding="utf-8") as f:
                        reader = csv.DictReader(f)
                        if "post_id" in (reader.fieldnames or []):
                            done_ids = {row["post_id"] for row in reader}
                    break
                except OSError as e:
                    log.warning(f"  {label}: could not read comments file (attempt {attempt+1}/3): {e}")
                    if attempt < 2:
                        time.sleep(5)
                    else:
                        log.warning(f"  {label}: skipping resume check — will re-fetch all posts")

        remaining = [(label, pid) for pid in featured if pid not in done_ids]
        log.info(f"  {label}: {len(featured)} featured, {len(done_ids)} done, "
                 f"{len(remaining)} remaining")
        pending.extend(remaining)

    return pending


_write_lock  = Lock()
_first_write : dict = {}

def flush(label: str, rows: list):
    with _write_lock:
        path  = COMMENTS_DIR / f"ph_comments_{label}.csv"
        first = _first_write.get(label, not path.exists())
        mode  = "w" if first else "a"
        for attempt in range(5):
            try:
                with open(path, mode, newline="", encoding="utf-8") as f:
                    w = csv.DictWriter(f, fieldnames=COMMENT_FIELDS)
                    if first:
                        w.writeheader()
                    w.writerows(rows)
                _first_write[label] = False
                return
            except OSError as e:
                log.warning(f"  flush({label}): write failed (attempt {attempt+1}/5): {e}")
                if attempt < 4:
                    time.sleep(10)
                else:
                    log.error(f"  flush({label}): giving up after 5 attempts — {len(rows)} rows lost")


# ── Worker ────────────────────────────────────────────────────────────────────

def worker(worker_id: int, bucket: TokenBucket, work_q: Queue,
           done_counter: list, total: int, comment_counter: list):
    buffer_by_label: dict = {}

    while True:
        try:
            label, post_id = work_q.get(timeout=3)
        except Empty:
            break

        comments = fetch_comments(bucket, post_id)

        if comments:
            buffer_by_label.setdefault(label, []).extend(comments)

        done_counter[0] += 1
        comment_counter[0] += len(comments)
        work_q.task_done()

        # Flush when buffer is large enough
        for lbl, rows in list(buffer_by_label.items()):
            if len(rows) >= SAVE_INTERVAL:
                flush(lbl, rows)
                buffer_by_label[lbl] = []

        if done_counter[0] % 100 == 0 or done_counter[0] == total:
            log.info(f"  [W{worker_id}/T{bucket.idx}] [{done_counter[0]:>6}/{total}]  "
                     f"comments={comment_counter[0]:,}  "
                     f"token_complexity={bucket.used()}")

    # Final flush
    for lbl, rows in buffer_by_label.items():
        if rows:
            flush(lbl, rows)


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    if ARGS.label:
        labels = [ARGS.label]
    else:
        labels = sorted(
            p.stem.replace("ph_posts_", "")
            for p in POSTS_DIR.glob("ph_posts_*.csv")
        )

    log.info(f"Tokens found  : {len(TOKENS)}")
    log.info(f"Workers       : {N_WORKERS}")
    log.info(f"Labels        : {labels}")
    if ARGS.min_votes:
        log.info(f"Min votes     : {ARGS.min_votes}+")
    if ARGS.limit:
        log.info(f"Test mode     : first {ARGS.limit} featured posts per label")
    log.info("")

    pending = load_all_pending(labels)
    if not pending:
        log.info("All featured posts already enriched. Nothing to do.")
        return

    total = len(pending)
    log.info(f"Total pending : {total:,} featured posts")
    log.info(f"Est. API calls: ~{int(total * 1.5):,} (avg 1.5 pages/post)")
    log.info(f"Est. time     : ~{int(total * 1.5 * COMMENT_COMPLEXITY / (RATE_LIMIT_MAX - RATE_LIMIT_BUFFER) * RATE_LIMIT_WINDOW / 60 / N_WORKERS):,} min")
    log.info("")

    buckets  = [TokenBucket(TOKENS[i % len(TOKENS)], i) for i in range(N_WORKERS)]
    work_q   = Queue()
    for item in pending:
        work_q.put(item)

    done_counter    = [0]
    comment_counter = [0]
    t_start = time.time()

    threads = [
        Thread(target=worker, args=(i, buckets[i], work_q, done_counter, total, comment_counter), daemon=True)
        for i in range(N_WORKERS)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    elapsed = time.time() - t_start
    log.info("")
    log.info(f"Done. {total:,} posts, {comment_counter[0]:,} comments in {elapsed/60:.1f} min")
    log.info(f"Output: {COMMENTS_DIR}/")


if __name__ == "__main__":
    main()
