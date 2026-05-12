#!/usr/bin/env python3
"""
Backfill missing website_status, website_domain, website_http_code
for URL CSVs where website_resolved is present but status columns are empty.

Primarily targets 2025_Q2 (~15,868 rows) and 2025_Q4 (~16,862 rows).

website_domain  — derived instantly from URL parsing (no HTTP call)
website_status  — HEAD request to each resolved URL
website_http_code — HTTP status code from HEAD request

Usage:
  python backfill_url_status.py                    # all quarters with gaps
  python backfill_url_status.py --label 2025_Q2    # single quarter
  python backfill_url_status.py --label 2025_Q4 --workers 10
  python backfill_url_status.py --dry-run          # show counts, no HTTP calls
"""

import sys
import subprocess
import argparse
import csv
import time
import logging
from pathlib import Path
from urllib.parse import urlparse
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from threading import Lock

for pkg in ("requests",):
    try:
        __import__(pkg)
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", pkg, "-q"])

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

# ── CLI ───────────────────────────────────────────────────────────────────────
_parser = argparse.ArgumentParser(description="Backfill URL status columns")
_parser.add_argument("--label",   type=str, default=None,
                     help="Single quarter label e.g. 2025_Q2 (default: all quarters with gaps)")
_parser.add_argument("--workers", type=int, default=8,
                     help="Parallel workers for HTTP checks (default: 8)")
_parser.add_argument("--timeout", type=float, default=5.0,
                     help="HTTP request timeout in seconds (default: 5)")
_parser.add_argument("--dry-run", action="store_true",
                     help="Show gap counts only, no HTTP calls or writes")
ARGS = _parser.parse_args()

URLS_DIR = Path("data/producthunt/urls")

APP_STORE_MAP = {
    "play.google.com":            "app_store_google",
    "apps.apple.com":             "app_store_apple",
    "microsoft.com/store":        "app_store_other",
    "galaxy.store":               "app_store_other",
    "appgallery.huawei.com":      "app_store_other",
    "chrome.google.com/webstore": "app_store_other",
}

CSV_FIELDS = ["id", "slug", "website_resolved", "website_domain",
              "website_status", "website_http_code"]

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    handlers=[logging.StreamHandler()],
)
logging.getLogger("urllib3").setLevel(logging.ERROR)
log = logging.getLogger(__name__)


# ── Helpers ───────────────────────────────────────────────────────────────────

def normalize_domain(url: str) -> str:
    if not url:
        return ""
    try:
        netloc = urlparse(url).netloc.lower()
        return netloc[4:] if netloc.startswith("www.") else netloc
    except Exception:
        return ""


def classify_url(final_url: str, http_code: int) -> str:
    if not http_code:
        return "dead"
    domain = normalize_domain(final_url)
    if "producthunt.com" in domain:
        return "ph_removed" if http_code in (404, 410) else "blocked"
    if http_code in (403, 429):
        return "blocked"
    if http_code >= 400:
        return "dead"
    for store_domain, label in APP_STORE_MAP.items():
        if store_domain in (final_url or ""):
            return label
    if 200 <= http_code < 400:
        return "live"
    return "dead"


def make_session() -> requests.Session:
    s = requests.Session()
    # connect=0: don't retry DNS/connection failures (domain is gone — retrying wastes time)
    # read=1: one retry on read timeouts (flaky servers)
    retry = Retry(total=1, connect=0, read=1, backoff_factor=0.3,
                  status_forcelist=[500, 502, 503, 504])
    s.mount("https://", HTTPAdapter(max_retries=retry))
    s.mount("http://",  HTTPAdapter(max_retries=retry))
    s.headers.update({
        "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
                      "AppleWebKit/537.36 (KHTML, like Gecko) "
                      "Chrome/124.0.0.0 Safari/537.36",
    })
    return s


def check_url(session: requests.Session, url: str, timeout: float) -> tuple[str, int]:
    """Returns (final_url, http_code). final_url follows redirects."""
    try:
        resp = session.get(url, timeout=timeout, allow_redirects=True,
                           stream=True)  # stream=True avoids downloading body
        resp.close()
        return str(resp.url), resp.status_code
    except requests.exceptions.SSLError:
        # Try http fallback
        try:
            fallback = url.replace("https://", "http://", 1)
            resp = session.get(fallback, timeout=timeout,
                               allow_redirects=True, stream=True)
            resp.close()
            return str(resp.url), resp.status_code
        except Exception:
            return url, 0
    except Exception:
        return url, 0


# ── Core backfill ─────────────────────────────────────────────────────────────

def backfill_quarter(label: str):
    path = URLS_DIR / f"ph_urls_{label}.csv"
    if not path.exists():
        log.warning(f"  [{label}] File not found: {path}")
        return

    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    # Find rows with website_resolved but missing website_status
    pending_idx = [
        i for i, r in enumerate(rows)
        if r.get("website_resolved") and not r.get("website_status")
    ]

    if not pending_idx:
        log.info(f"  [{label}] No gaps found — skipping")
        return

    log.info(f"  [{label}] {len(pending_idx):,} rows to backfill "
             f"(out of {len(rows):,} total)")

    # Instantly fill website_domain from URL parsing (no HTTP needed)
    for i in pending_idx:
        url = rows[i].get("website_resolved", "")
        rows[i]["website_domain"] = normalize_domain(url)

    if ARGS.dry_run:
        log.info(f"  [{label}] Dry run — skipping HTTP checks")
        return

    # HTTP checks for status + http_code
    done      = [0]
    lock      = Lock()
    total     = len(pending_idx)
    session   = make_session()
    step      = max(50, total // 20)
    # Per-URL hard deadline: 3× the request timeout (covers SSL hangs)
    URL_DEADLINE = ARGS.timeout * 3

    def flush_to_disk():
        with open(path, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=CSV_FIELDS)
            w.writeheader()
            w.writerows(rows)

    def process(i: int):
        url = rows[i]["website_resolved"]
        final_url, http_code = check_url(session, url, ARGS.timeout)
        rows[i]["website_status"]    = classify_url(final_url, http_code)
        rows[i]["website_http_code"] = str(http_code) if http_code else ""
        with lock:
            done[0] += 1
            if done[0] % step == 0 or done[0] == total:
                log.info(f"  [{label}] {done[0]:>6}/{total}  "
                         f"last_status={rows[i]['website_status']}")

    pool          = ThreadPoolExecutor(max_workers=ARGS.workers)
    future_to_idx = {pool.submit(process, i): i for i in pending_idx}
    pending_set   = set(future_to_idx)
    last_save     = time.time()

    while pending_set:
        done_set, pending_set = wait(pending_set, timeout=URL_DEADLINE,
                                     return_when=FIRST_COMPLETED)

        for f in done_set:
            if f.exception():
                log.warning(f"  [{label}] Worker error: {f.exception()}")

        # Nothing completed within deadline — threads are genuinely hung
        if not done_set and pending_set:
            hung = len(pending_set)
            log.warning(f"  [{label}] {hung} URL(s) hung after {URL_DEADLINE:.0f}s "
                        f"— marking as dead and continuing")
            for f in pending_set:
                idx = future_to_idx[f]
                rows[idx]["website_status"]    = "dead"
                rows[idx]["website_http_code"] = ""
                with lock:
                    done[0] += 1
            pending_set.clear()

        # Periodic save every 60s
        if time.time() - last_save >= 60:
            flush_to_disk()
            log.info(f"  [{label}] Checkpoint saved ({done[0]}/{total})")
            last_save = time.time()

    # Shut down without waiting for any still-running hung threads (daemon threads exit with process)
    pool.shutdown(wait=False)

    # Final save
    flush_to_disk()

    statuses = {}
    for i in pending_idx:
        s = rows[i]["website_status"]
        statuses[s] = statuses.get(s, 0) + 1
    log.info(f"  [{label}] Done. Status breakdown: {statuses}")
    log.info(f"  [{label}] Written → {path}")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    if ARGS.label:
        labels = [ARGS.label]
    else:
        # Auto-detect quarters with gaps
        labels = []
        for path in sorted(URLS_DIR.glob("ph_urls_*.csv")):
            label = path.stem.replace("ph_urls_", "")
            with open(path, newline="", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            gaps = sum(
                1 for r in rows
                if r.get("website_resolved") and not r.get("website_status")
            )
            if gaps > 0:
                labels.append(label)
                log.info(f"  {label}: {gaps:,} rows with gaps")

    if not labels:
        log.info("No gaps found across all URL CSVs. Nothing to do.")
        return

    log.info(f"\nQuarters to backfill: {labels}")
    if ARGS.dry_run:
        log.info("Dry run mode — no HTTP calls or writes.\n")

    t_start = time.time()
    for label in labels:
        backfill_quarter(label)

    elapsed = time.time() - t_start
    log.info(f"\nAll done in {elapsed/60:.1f} min.")


if __name__ == "__main__":
    main()
