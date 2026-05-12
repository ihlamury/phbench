#!/usr/bin/env python3
"""
Product Hunt Data Pipeline
Pulls all posts + comments for a target year for research/academic use.

Usage:
    python ph_pipeline.py --year 2023
    python ph_pipeline.py --year 2023 --no-comments
    python ph_pipeline.py --year 2019 --start 2019-01-01 --end 2019-03-31 --label 2019_Q1
    python ph_pipeline.py            # defaults to 2024
"""

import sys
import subprocess
import argparse

# ── Auto-install missing packages ─────────────────────────────────────────────
def _install(pkg):
    subprocess.check_call([sys.executable, "-m", "pip", "install", pkg, "-q"])

for _pkg in ("requests", "python-dotenv"):
    try:
        __import__(_pkg.replace("-", "_").split(".")[0])
    except ImportError:
        print(f"Installing {_pkg}...")
        _install(_pkg)

import os
import csv
import time
import logging
from pathlib import Path
from collections import deque

import requests
from dotenv import load_dotenv

load_dotenv()

# ── CLI arguments ─────────────────────────────────────────────────────────────
_parser = argparse.ArgumentParser(description="Product Hunt data pipeline")
_parser.add_argument("--year",        type=int, default=2024,  help="Year to pull (default: 2024)")
_parser.add_argument("--start",       type=str, default=None,  help="Start date override YYYY-MM-DD")
_parser.add_argument("--end",         type=str, default=None,  help="End date override YYYY-MM-DD")
_parser.add_argument("--label",       type=str, default=None,  help="Output file label (default: YEAR)")
_parser.add_argument("--no-comments", action="store_true",     help="Skip comment fetching")
ARGS = _parser.parse_args()

YEAR        = ARGS.year
NO_COMMENTS = ARGS.no_comments
LABEL       = ARGS.label or str(YEAR)

# ── Config ────────────────────────────────────────────────────────────────────
API_TOKEN = os.getenv("PRODUCT_HUNT_API_TOKEN")
if not API_TOKEN:
    raise SystemExit("ERROR: PRODUCT_HUNT_API_TOKEN not found in .env")

ENDPOINT = "https://api.producthunt.com/v2/api/graphql"
HEADERS  = {
    "Authorization": f"Bearer {API_TOKEN}",
    "Content-Type":  "application/json",
    "Accept":        "application/json",
}

Path("data/producthunt/posts").mkdir(parents=True, exist_ok=True)
Path("data/producthunt/comments").mkdir(parents=True, exist_ok=True)
POSTS_FILE    = f"data/producthunt/posts/ph_posts_{LABEL}.csv"
COMMENTS_FILE = f"data/producthunt/comments/ph_comments_{LABEL}.csv"

YEAR_START = f"{ARGS.start}T00:00:00Z" if ARGS.start else f"{YEAR}-01-01T00:00:00Z"
YEAR_END   = f"{ARGS.end}T23:59:59Z"   if ARGS.end   else f"{YEAR}-12-31T23:59:59Z"

POSTS_PER_PAGE    = 20   # PH max per page
COMMENTS_PER_PAGE = 20

# Rate limit: 6250 complexity points per 15-min rolling window
RATE_LIMIT_MAX    = 6250
RATE_LIMIT_WINDOW = 15 * 60   # seconds
RATE_LIMIT_BUFFER = 500       # stop at 5750 to stay safe

# Rough per-query complexity estimates (used for sleep decisions)
# Complexity estimates — kept low since local limiter drives sleeps, not real 429s
# If PH returns a real 429, exponential backoff handles it automatically
POST_QUERY_COMPLEXITY     = 15
COMMENT_QUERY_COMPLEXITY  = 10

# Hard minimum delay between every API call regardless of rate limit estimate
MIN_DELAY_BETWEEN_CALLS   = 0.5  # seconds

SAVE_INTERVAL     = 20    # flush to disk every N posts
PROGRESS_INTERVAL = 50    # print status line every N posts

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(f"logs/ph_pipeline_{YEAR}.log", encoding="utf-8"),
    ],
)
log = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════════════════════
# GraphQL queries
# ═══════════════════════════════════════════════════════════════════════════════

POSTS_QUERY = """
query GetPosts($after: String, $postedAfter: DateTime, $postedBefore: DateTime) {
  posts(
    first: 20
    after: $after
    postedAfter: $postedAfter
    postedBefore: $postedBefore
    order: NEWEST
  ) {
    pageInfo { hasNextPage endCursor }
    edges {
      node {
        id
        name
        tagline
        description
        votesCount
        commentsCount
        reviewsCount
        reviewsRating
        createdAt
        featuredAt
        website
        slug
        topics {
          edges { node { name } }
        }
        makers {
          id
          name
          followersCount
        }
      }
    }
  }
}
"""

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


# ═══════════════════════════════════════════════════════════════════════════════
# Rate limiter — rolling 15-min window
# ═══════════════════════════════════════════════════════════════════════════════

class RateLimiter:
    def __init__(self):
        self.window  = RATE_LIMIT_WINDOW
        self.maximum = RATE_LIMIT_MAX
        self.safe    = RATE_LIMIT_MAX - RATE_LIMIT_BUFFER
        # deque of (timestamp, points)
        self._log    = deque()

    def _purge(self):
        cutoff = time.monotonic() - self.window
        while self._log and self._log[0][0] < cutoff:
            self._log.popleft()

    def current(self):
        self._purge()
        return sum(p for _, p in self._log)

    def charge(self, points: int):
        """Record points. Sleep automatically when approaching the limit."""
        self._purge()
        used = self.current()

        if used + points >= self.safe:
            # Find earliest entry that will expire to free enough headroom
            needed = (used + points) - self.safe
            freed  = 0
            for ts, p in self._log:
                freed += p
                if freed >= needed:
                    wake_at    = ts + self.window
                    sleep_secs = max(0, wake_at - time.monotonic()) + 5
                    log.info(
                        f"Rate limit: {used}/{self.maximum} used — "
                        f"sleeping {sleep_secs:.0f}s to reset headroom"
                    )
                    time.sleep(sleep_secs)
                    self._purge()
                    break

        self._log.append((time.monotonic(), points))

    def status(self):
        return self.current(), self.maximum


limiter = RateLimiter()


# ═══════════════════════════════════════════════════════════════════════════════
# HTTP / GraphQL
# ═══════════════════════════════════════════════════════════════════════════════

def gql(query: str, variables: dict, complexity: int, retries: int = 6):
    """
    Execute one GraphQL request.
    - Charges complexity to the rate limiter before the request.
    - Exponential backoff on 429 or network errors.
    - Returns the parsed JSON data dict, or None on failure.
    """
    limiter.charge(complexity)
    time.sleep(MIN_DELAY_BETWEEN_CALLS)  # hard pace — prevents 429 regardless of estimate

    for attempt in range(retries):
        try:
            resp = requests.post(
                ENDPOINT,
                headers=HEADERS,
                json={"query": query, "variables": variables},
                timeout=30,
            )

            if resp.status_code == 429:
                # On first hit sleep the full window so PH's counter fully resets.
                # Subsequent hits use exponential backoff.
                wait = RATE_LIMIT_WINDOW if attempt == 0 else 10 * (2 ** attempt)
                log.warning(f"429 Too Many Requests — sleeping {wait}s to reset window (attempt {attempt+1}/{retries})")
                time.sleep(wait)
                continue

            resp.raise_for_status()
            payload = resp.json()

            if "errors" in payload:
                log.error(f"GraphQL errors: {payload['errors']}")
                if attempt < retries - 1:
                    time.sleep(2 ** attempt)
                    continue
                return None

            # Update rate-limit tracking from response headers when available
            remaining = resp.headers.get("X-Rate-Limit-Remaining-Points-For-Window-15-Minutes")
            if remaining:
                log.debug(f"Server rate-limit remaining: {remaining}")

            return payload

        except requests.RequestException as exc:
            wait = 5 * (2 ** attempt)
            log.warning(f"Request error: {exc} — retrying in {wait}s")
            time.sleep(wait)

    log.error("Exceeded max retries; giving up on this request.")
    return None


# ═══════════════════════════════════════════════════════════════════════════════
# CSV helpers
# ═══════════════════════════════════════════════════════════════════════════════

POST_FIELDS = [
    "id", "name", "slug", "tagline", "description",
    "votesCount", "commentsCount", "reviewsCount", "reviewsRating",
    "createdAt", "featuredAt", "website",
    "topics",                          # pipe-separated list
    "makers_ids", "makers_names", "makers_followers",  # pipe-separated
]

COMMENT_FIELDS = [
    "id", "post_id", "body", "createdAt", "votesCount",
    "user_id", "user_name", "user_followersCount",
    "user_profileImage", "user_websiteUrl", "user_twitterUsername",
]


def load_saved_ids(filepath: str) -> set:
    """Return post IDs already persisted so we can skip them on resume."""
    p = Path(filepath)
    if not p.exists():
        return set()
    with open(p, newline="", encoding="utf-8") as f:
        return {row["id"] for row in csv.DictReader(f)}


def _write_rows(filepath: str, fields: list, rows: list, first_write: bool):
    mode = "w" if first_write else "a"
    with open(filepath, mode, newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        if first_write:
            w.writeheader()
        w.writerows(rows)


# ═══════════════════════════════════════════════════════════════════════════════
# Data extraction
# ═══════════════════════════════════════════════════════════════════════════════

def extract_post(node: dict) -> dict:
    topics  = [e["node"]["name"] for e in node.get("topics", {}).get("edges", [])]
    makers  = node.get("makers") or []
    return {
        "id":            node["id"],
        "name":          node.get("name", ""),
        "slug":          node.get("slug", ""),
        "tagline":       node.get("tagline", ""),
        "description":   (node.get("description") or "")[:2000].replace("\n", " "),
        "votesCount":    node.get("votesCount", 0),
        "commentsCount": node.get("commentsCount", 0),
        "reviewsCount":  node.get("reviewsCount", 0),
        "reviewsRating": node.get("reviewsRating", ""),
        "createdAt":     node.get("createdAt", ""),
        "featuredAt":    node.get("featuredAt", ""),
        "website":       node.get("website", ""),
        "topics":        "|".join(topics),
        "makers_ids":       "|".join(str(m.get("id", ""))            for m in makers),
        "makers_names":     "|".join(m.get("name", "")               for m in makers),
        "makers_followers": "|".join(str(m.get("followersCount", 0)) for m in makers),
    }


def extract_comment(node: dict, post_id: str) -> dict:
    user = node.get("user") or {}
    return {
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
    }


# ═══════════════════════════════════════════════════════════════════════════════
# Comment fetcher (paginated)
# ═══════════════════════════════════════════════════════════════════════════════

def fetch_comments(post_id: str) -> list:
    """Paginate through ALL comments for a post and return them."""
    comments = []
    cursor   = None

    while True:
        data = gql(COMMENTS_QUERY, {"postId": post_id, "after": cursor}, COMMENT_QUERY_COMPLEXITY)
        if not data:
            break

        post_data = (data.get("data") or {}).get("post")
        if not post_data:
            log.warning(f"No post data returned for post_id {post_id} — skipping comments")
            break

        comments_obj = post_data.get("comments") or {}
        edges        = comments_obj.get("edges", [])
        page_info    = comments_obj.get("pageInfo", {})

        for edge in edges:
            comments.append(extract_comment(edge["node"], post_id))

        if not page_info.get("hasNextPage"):
            break
        cursor = page_info.get("endCursor")

    return comments


# ═══════════════════════════════════════════════════════════════════════════════
# Git progress commit (used in CI to persist data mid-run)
# ═══════════════════════════════════════════════════════════════════════════════

def commit_progress(label: str, posts_saved: int):
    """Commit the current posts CSV to git. Non-fatal if git is unavailable."""
    try:
        subprocess.run(["git", "config", "user.email", "actions@github.com"], check=True)
        subprocess.run(["git", "config", "user.name",  "GitHub Actions"],     check=True)
        subprocess.run(["git", "fetch", "origin"],                             check=True)
        subprocess.run(["git", "reset", "--soft", "origin/main"],             check=True)
        subprocess.run("git add -f data/producthunt/posts/ph_posts_*.csv data/producthunt/comments/ph_comments_*.csv", check=True, shell=True)
        # Use shell=True for the diff+commit one-liner so the || operator works
        subprocess.run(
            f'git diff --staged --quiet || git commit -m '
            f'"data: {label} progress — {posts_saved:,} posts"',
            check=True, shell=True,
        )
        subprocess.run(["git", "push"],                                        check=True)
        print(f"  Committed {posts_saved:,} posts to repo")
    except Exception as e:
        print(f"  Commit failed (non-fatal): {e}")


# ═══════════════════════════════════════════════════════════════════════════════
# Main pipeline
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    flags = "no-comments" if NO_COMMENTS else "posts + comments"
    log.info(f"{'='*60}")
    log.info(f"  Product Hunt Pipeline  |  Label: {LABEL}  |  Mode: {flags}")
    log.info(f"  Date range: {YEAR_START}  →  {YEAR_END}")
    log.info(f"{'='*60}")

    # Resume support — skip posts already on disk
    saved_ids = load_saved_ids(POSTS_FILE)
    if saved_ids:
        log.info(f"Resuming: {len(saved_ids)} posts already saved — skipping them.")

    # Track whether we've written the CSV headers yet this run
    posts_first_write    = not Path(POSTS_FILE).exists()
    comments_first_write = not Path(COMMENTS_FILE).exists()

    # In-memory batch buffers
    post_batch    = []
    comment_batch = []

    # Running totals for this run
    run_posts    = 0
    run_comments = 0
    run_websites = 0
    run_dates    = []

    # Git commit threshold — commit every 5000 posts in CI
    COMMIT_INTERVAL  = 5000
    last_commit_at   = len(saved_ids)  # account for already-saved posts on resume

    cursor = None

    while True:
        data = gql(
            POSTS_QUERY,
            {"after": cursor, "postedAfter": YEAR_START, "postedBefore": YEAR_END},
            POST_QUERY_COMPLEXITY,
        )
        if not data:
            log.error("Failed to fetch posts page — stopping.")
            break

        posts_obj = (data.get("data") or {}).get("posts", {})
        edges     = posts_obj.get("edges", [])
        page_info = posts_obj.get("pageInfo", {})

        if not edges:
            log.info("No edges returned — done.")
            break

        for edge in edges:
            node    = edge["node"]
            post    = extract_post(node)
            post_id = post["id"]

            # Skip if already saved (resume mode)
            if post_id in saved_ids:
                continue

            # Fetch all comments for this post (skipped with --no-comments)
            comments = [] if NO_COMMENTS else fetch_comments(post_id)

            post_batch.append(post)
            comment_batch.extend(comments)
            saved_ids.add(post_id)

            run_posts    += 1
            run_comments += len(comments)
            if post["website"]:
                run_websites += 1
            if post["createdAt"]:
                run_dates.append(post["createdAt"])

            # Progress line every PROGRESS_INTERVAL posts
            if run_posts % PROGRESS_INTERVAL == 0:
                used, limit = limiter.status()
                print(
                    f"  Post {run_posts:,} | Year {YEAR} | "
                    f"Comments so far: {run_comments:,} | "
                    f"Rate limit: {used:.0f}/{limit} used"
                )

            # Git commit every COMMIT_INTERVAL posts (persists progress in CI)
            total_saved = len(saved_ids)
            if total_saved - last_commit_at >= COMMIT_INTERVAL:
                # Flush current batch first so the commit includes latest data
                if post_batch:
                    _write_rows(POSTS_FILE,    POST_FIELDS,    post_batch,    posts_first_write)
                    _write_rows(COMMENTS_FILE, COMMENT_FIELDS, comment_batch, comments_first_write)
                    posts_first_write    = False
                    comments_first_write = False
                    post_batch    = []
                    comment_batch = []
                commit_progress(LABEL, total_saved)
                last_commit_at = total_saved

            # Incremental flush every SAVE_INTERVAL posts
            if len(post_batch) >= SAVE_INTERVAL:
                _write_rows(POSTS_FILE,    POST_FIELDS,    post_batch,    posts_first_write)
                _write_rows(COMMENTS_FILE, COMMENT_FIELDS, comment_batch, comments_first_write)
                posts_first_write    = False
                comments_first_write = False
                log.info(
                    f"  Flushed {len(post_batch)} posts / "
                    f"{len(comment_batch)} comments to disk"
                )
                post_batch    = []
                comment_batch = []

        if not page_info.get("hasNextPage"):
            log.info("Last page reached.")
            break
        cursor = page_info.get("endCursor")

    # Final flush
    if post_batch:
        _write_rows(POSTS_FILE,    POST_FIELDS,    post_batch,    posts_first_write)
        _write_rows(COMMENTS_FILE, COMMENT_FIELDS, comment_batch, comments_first_write)
        log.info(f"  Final flush: {len(post_batch)} posts / {len(comment_batch)} comments")

    # ── Summary ───────────────────────────────────────────────────────────────
    total_saved = len(saved_ids)
    date_range  = f"{min(run_dates)[:10]}  →  {max(run_dates)[:10]}" if run_dates else "N/A"
    avg_comments = run_comments / run_posts if run_posts else 0

    # Read avg votes from file (includes previously saved rows)
    avg_votes = 0.0
    if Path(POSTS_FILE).exists():
        with open(POSTS_FILE, newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
            if rows:
                avg_votes = sum(int(r.get("votesCount") or 0) for r in rows) / len(rows)

    match_pct = (run_websites / run_posts * 100) if run_posts else 0

    print()
    print("=" * 60)
    print(f"  PIPELINE COMPLETE  —  {LABEL}")
    print("=" * 60)
    print(f"  Total posts saved        : {total_saved:,}")
    print(f"  Posts pulled this run    : {run_posts:,}")
    print(f"  Total comments pulled    : {run_comments:,}")
    print(f"  Date range               : {date_range}")
    print(f"  Posts with website URL   : {run_websites:,}  ({match_pct:.1f}% Crunchbase match est.)")
    print(f"  Avg comments / post      : {avg_comments:.1f}")
    print(f"  Avg votes    / post      : {avg_votes:.1f}")
    print(f"  Posts file               : {POSTS_FILE}")
    print(f"  Comments file            : {COMMENTS_FILE}")
    print("=" * 60)


if __name__ == "__main__":
    main()
