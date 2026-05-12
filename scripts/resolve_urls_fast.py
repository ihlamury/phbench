#!/usr/bin/env python3
"""
Fast URL Resolver — curl_cffi with Cloudflare-resistant session management.

Cloudflare bypass strategy (layered):
  1. Persistent Session per worker — keeps cf_bm / cf_clearance cookies alive
  2. Session warm-up — visits PH homepage to acquire cookies before redirect URLs
  3. cf_clearance injection — Playwright solves the JS challenge once at startup,
     injects the token into all sessions; auto-refreshes every 25 minutes
  4. Rate control — 2 workers × 2–3.5s jitter delay = ~40 req/min aggregate
     (well within Cloudflare's safe zone for a residential IP)
  5. TLS fingerprint rotation — each worker uses a distinct browser profile

URL resolution strategy per post:
  1. Session.get(redirect_url) → follows PH redirect directly
  2. If still on PH → fetch /posts/{slug}, parse visit-website-button href
  3. Classify result: live | dead | ph_removed | blocked | app_store_*

Speed: ~40 req/min (conservative). 5,000 URLs ≈ 2 hours unattended.

Usage:
    python resolve_urls_fast.py --label 2019_Q1
    python resolve_urls_fast.py --label 2019_Q1 --limit 20      # test mode
    python resolve_urls_fast.py --label 2024 --workers 2        # full run
    python resolve_urls_fast.py --label 2024 --no-playwright     # skip CF cookie injection
"""

import sys
import subprocess
import argparse
import csv
import time
import random
from pathlib import Path
from urllib.parse import urlparse
from threading import Thread, Lock
from queue import Queue, Empty

for pkg in ("curl_cffi", "beautifulsoup4"):
    try:
        __import__("curl_cffi" if pkg == "curl_cffi" else "bs4")
    except ImportError:
        print(f"Installing {pkg}...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", pkg, "-q"])

from curl_cffi import requests as cffi
from bs4 import BeautifulSoup

# ── CLI ───────────────────────────────────────────────────────────────────────
_parser = argparse.ArgumentParser(description="Fast PH URL resolver — CF-resistant")
_parser.add_argument("--label",         type=str, required=True)
_parser.add_argument("--limit",         type=int, default=None,
                     help="Process only first N posts (test mode)")
_parser.add_argument("--workers",       type=int, default=2,
                     help="Parallel workers (default: 2, max recommended: 5 on fresh IPs)")
_parser.add_argument("--delay-min",    type=float, default=2.0,
                     help="Min seconds between requests per worker (default: 2.0)")
_parser.add_argument("--delay-max",    type=float, default=3.5,
                     help="Max seconds between requests per worker (default: 3.5)")
_parser.add_argument("--no-playwright", action="store_true",
                     help="Skip cf_clearance injection (faster startup, lower success rate)")
_parser.add_argument("--offset",        type=int, default=0,
                     help="Skip first N posts from the CSV (for parallel splits)")
_parser.add_argument("--part",          type=str, default="",
                     help="Part suffix for output file e.g. 'p1' → ph_urls_2025_Q3_p1.csv")
ARGS = _parser.parse_args()

LABEL       = ARGS.label
POSTS_FILE  = f"data/producthunt/posts/ph_posts_{LABEL}.csv"
_suffix     = f"_{ARGS.part}" if ARGS.part else ""
OUTPUT_FILE = f"data/producthunt/urls/ph_urls_{LABEL}{_suffix}.csv"
Path("data/producthunt/urls").mkdir(parents=True, exist_ok=True)

# ── Config ────────────────────────────────────────────────────────────────────
SAVE_INTERVAL       = 100
REQUEST_TIMEOUT     = 12       # seconds per request
DELAY_MIN           = ARGS.delay_min   # minimum seconds between requests per worker
DELAY_MAX           = ARGS.delay_max   # maximum seconds between requests per worker
CF_COOKIE_REFRESH   = 25 * 60  # refresh cf_clearance every 25 minutes

# Confirmed working profiles for this curl_cffi version (Firefox unsupported)
IMPERSONATE_PROFILES = [
    "chrome120",
    "safari17_0",
    "edge101",
    "chrome116",
    "safari15_5",
    "edge99",
    "chrome110",
    "safari15_3",
    "chrome107",
    "chrome99",
]

APP_STORE_MAP = {
    "play.google.com":            "app_store_google",
    "apps.apple.com":             "app_store_apple",
    "microsoft.com/store":        "app_store_other",
    "galaxy.store":               "app_store_other",
    "appgallery.huawei.com":      "app_store_other",
    "chrome.google.com/webstore": "app_store_other",
}

OUTPUT_FIELDS = [
    "id", "slug",
    "website_resolved",
    "website_domain",
    "website_status",
    "website_http_code",
]

# ── Shared CF cookie state ────────────────────────────────────────────────────
_cf_cookies      = {}          # {"cf_clearance": "...", "__cf_bm": "..."}
_cf_cookies_lock = Lock()
_cf_last_refresh = 0.0         # epoch time of last Playwright refresh


# ═════════════════════════════════════════════════════════════════════════════
# Helpers
# ═════════════════════════════════════════════════════════════════════════════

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


_CF_BLOCK_PHRASES = (
    "just a moment",
    "security verification",
    "checking your browser",
    "enable javascript and cookies",
    "_cf_chl_opt",
    "cf-spinner",
    "1015",   # CF error 1015: rate limited
    "1020",   # CF error 1020: access denied
)

def _classify_response(resp, input_url: str = "") -> str:
    """
    Returns: "ok" | "cf_block" | "redirect_failed" | "genuine_404"
    """
    status = resp.status_code
    final  = str(resp.url)
    ph_domain = "producthunt.com" in normalize_domain(final)

    if status in (403, 429):
        return "cf_block"

    try:
        snippet = resp.text[:800].lower()
    except Exception:
        snippet = ""

    if any(phrase in snippet for phrase in _CF_BLOCK_PHRASES):
        return "cf_block"

    # Redirect didn't fire: strip query string and compare paths
    if input_url and ph_domain:
        input_path = input_url.split("?")[0].rstrip("/")
        final_path = final.split("?")[0].rstrip("/")
        if input_path == final_path:
            return "redirect_failed"

    if status == 404 and ph_domain:
        # Has cf-ray header → Cloudflare challenge masquerading as 404
        if "cf-ray" in resp.headers:
            return "cf_block"
        return "genuine_404"

    return "ok"


# ═════════════════════════════════════════════════════════════════════════════
# Playwright — cf_clearance acquisition and refresh
# ═════════════════════════════════════════════════════════════════════════════

def _acquire_cf_cookies(verbose: bool = True) -> dict:
    """
    Launch real Chrome via Playwright, visit PH homepage, solve the JS
    challenge, and return the resulting Cloudflare cookies.
    """
    try:
        from playwright.sync_api import sync_playwright
        try:
            from playwright_stealth import stealth_sync
        except ImportError:
            from playwright_stealth import Stealth
            stealth_sync = lambda page: Stealth().apply_stealth_sync(page)
    except ImportError:
        if verbose:
            print("  [CF] Playwright not installed — skipping cookie injection")
        return {}

    BROWSER_UA = (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    )

    if verbose:
        print("  [CF] Launching Chrome to acquire cf_clearance...")

    cookies = {}
    try:
        with sync_playwright() as pw:
            browser = pw.chromium.launch(
                headless=False, channel="chrome", slow_mo=200
            )
            ctx = browser.new_context(
                user_agent=BROWSER_UA,
                viewport={"width": 1280, "height": 800},
                locale="en-US",
            )
            page = ctx.new_page()
            stealth_sync(page)

            # Visit homepage — triggers CF JS challenge, which real Chrome solves
            page.goto("https://www.producthunt.com/", wait_until="domcontentloaded", timeout=30000)
            time.sleep(5)  # give CF JS challenge time to auto-solve

            # Extract cookies
            raw = ctx.cookies(urls=["https://www.producthunt.com"])
            cookies = {c["name"]: c["value"] for c in raw
                       if c["name"] in ("cf_clearance", "__cf_bm", "__cflb")}

            browser.close()
    except Exception as e:
        if verbose:
            print(f"  [CF] Playwright error: {e}")

    if cookies and verbose:
        names = ", ".join(cookies.keys())
        print(f"  [CF] Acquired cookies: {names}")
    elif verbose:
        print("  [CF] No CF cookies found — proceeding without injection")

    return cookies


def refresh_cf_cookies_if_needed(session: cffi.Session, force: bool = False):
    """
    Inject current cf_clearance into the session; refresh via Playwright
    if the cookies are stale (older than CF_COOKIE_REFRESH seconds).
    Thread-safe.
    """
    global _cf_cookies, _cf_last_refresh

    with _cf_cookies_lock:
        needs_refresh = force or (time.time() - _cf_last_refresh > CF_COOKIE_REFRESH)
        if needs_refresh and not ARGS.no_playwright:
            new_cookies = _acquire_cf_cookies(verbose=True)
            if new_cookies:
                _cf_cookies     = new_cookies
                _cf_last_refresh = time.time()

        # Inject whatever cookies we have into this session
        for name, value in _cf_cookies.items():
            session.cookies.set(name, value, domain=".producthunt.com")


# ═════════════════════════════════════════════════════════════════════════════
# Session factory
# ═════════════════════════════════════════════════════════════════════════════

def create_worker_session(worker_id: int) -> cffi.Session:
    """
    Create a persistent curl_cffi Session for one worker:
      - Sticky browser fingerprint
      - CF cookies injected
      - Warm-up requests to build cf_bm cookie
    """
    profile = IMPERSONATE_PROFILES[worker_id % len(IMPERSONATE_PROFILES)]
    session = cffi.Session(impersonate=profile)

    # Set Referer — absence is a bot signal
    session.headers.update({
        "Referer":                  "https://www.producthunt.com/",
        "Accept-Language":          "en-US,en;q=0.9",
        "Upgrade-Insecure-Requests": "1",
        "Cache-Control":            "max-age=0",
    })

    # Inject cf_clearance (if available)
    refresh_cf_cookies_if_needed(session)

    # Warm-up: visit homepage to build __cf_bm session cookie
    try:
        session.get("https://www.producthunt.com/", timeout=10, allow_redirects=True)
        time.sleep(random.uniform(1.5, 2.5))
    except Exception:
        pass

    return session, profile


# ═════════════════════════════════════════════════════════════════════════════
# Core resolution
# ═════════════════════════════════════════════════════════════════════════════

def session_get(session: cffi.Session, url: str, retries: int = 3) -> tuple:
    """
    GET via persistent session. Detects CF blocks and retries with backoff.
    Returns (final_url, http_code). On network error returns (url, 0).
    """
    for attempt in range(retries + 1):
        try:
            resp = session.get(url, timeout=REQUEST_TIMEOUT, allow_redirects=True)
            verdict = _classify_response(resp, input_url=url)

            if verdict in ("cf_block", "redirect_failed"):
                if attempt < retries:
                    sleep_secs = 20 * (attempt + 1)   # 20s → 40s → 60s
                    time.sleep(sleep_secs)
                    # Refresh CF cookies mid-run if we keep getting blocked
                    if attempt >= 1:
                        refresh_cf_cookies_if_needed(session)
                    continue
                # Exhausted — mark as blocked (not ph_removed)
                return str(resp.url), 403

            return str(resp.url), resp.status_code

        except Exception:
            return url, 0

    return url, 0


def fetch_button_url(session: cffi.Session, slug: str, retries: int = 3) -> tuple:
    """
    Fetch /posts/{slug} and extract visit-website-button href.
    Returns (href, is_cf_blocked).
    is_cf_blocked=True means we should mark as 'blocked' not 'ph_removed'.
    """
    ph_url = f"https://www.producthunt.com/posts/{slug}"
    for attempt in range(retries + 1):
        try:
            resp = session.get(ph_url, timeout=REQUEST_TIMEOUT, allow_redirects=True)
            verdict = _classify_response(resp)
            if verdict == "cf_block":
                if attempt < retries:
                    time.sleep(20 * (attempt + 1))
                    if attempt >= 1:
                        refresh_cf_cookies_if_needed(session)
                    continue
                return "", True   # CF blocked after retries
            soup = BeautifulSoup(resp.text, "html.parser")
            btn  = soup.find(attrs={"data-test": "visit-website-button"})
            href = btn["href"] if btn and btn.get("href") else ""
            return href, False    # genuine result (button or no button)
        except Exception:
            return "", False
    return "", True   # exhausted


def resolve_post(post: dict, session: cffi.Session) -> dict:
    slug         = post["slug"]
    redirect_url = post.get("website", "")

    website_resolved  = ""
    website_domain    = ""
    website_status    = "dead"
    website_http_code = 0

    # ── Step 1: follow PH redirect directly ──────────────────────────────
    if redirect_url:
        final_url, http_code  = session_get(session, redirect_url)
        website_resolved      = final_url
        website_http_code     = http_code
        website_status        = classify_url(final_url, http_code)

    # ── Step 2: still on PH? parse /posts/{slug} for button href ─────────
    still_on_ph = "producthunt.com" in normalize_domain(website_resolved)
    if still_on_ph and slug:
        href, cf_blocked = fetch_button_url(session, slug)
        if href:
            final_url, http_code  = session_get(session, href)
            website_resolved      = final_url
            website_http_code     = http_code
            website_status        = classify_url(final_url, http_code)
        elif cf_blocked:
            # Button page was CF-blocked — don't classify as ph_removed
            website_status    = "blocked"
            website_http_code = 403
        else:
            # Genuine PH page with no Visit Website button
            website_status    = "ph_removed"
            website_http_code = 404

    # ── Normalize domain ──────────────────────────────────────────────────
    if website_status == "live" or website_status.startswith("app_store"):
        website_domain = normalize_domain(website_resolved)

    return {
        "id":                post["id"],
        "slug":              slug,
        "website_resolved":  website_resolved,
        "website_domain":    website_domain,
        "website_status":    website_status,
        "website_http_code": website_http_code,
    }


# ═════════════════════════════════════════════════════════════════════════════
# CSV helpers
# ═════════════════════════════════════════════════════════════════════════════

def load_resolved(filepath: str) -> set:
    p = Path(filepath)
    if not p.exists():
        return set()
    with open(p, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if "id" not in (reader.fieldnames or []):
            print(f"  WARNING: {filepath} has no valid header — treating as empty")
            return set()
        return {row["id"] for row in reader}


def flush(filepath: str, rows: list, first_write: bool):
    mode = "w" if first_write else "a"
    with open(filepath, mode, newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=OUTPUT_FIELDS)
        if first_write:
            w.writeheader()
        w.writerows(rows)


# ═════════════════════════════════════════════════════════════════════════════
# Main
# ═════════════════════════════════════════════════════════════════════════════

def main():
    if not Path(POSTS_FILE).exists():
        raise SystemExit(f"ERROR: {POSTS_FILE} not found")

    with open(POSTS_FILE, newline="", encoding="utf-8") as f:
        all_posts = [r for r in csv.DictReader(f) if r.get("slug")]

    if ARGS.offset:
        all_posts = all_posts[ARGS.offset:]
    if ARGS.limit:
        all_posts = all_posts[:ARGS.limit]
        print(f"Test mode: processing first {ARGS.limit} posts only")

    resolved_ids = load_resolved(OUTPUT_FILE)
    pending      = [p for p in all_posts if p["id"] not in resolved_ids]
    n_workers    = max(1, ARGS.workers)

    print(f"Label           : {LABEL}")
    print(f"Posts with slug : {len(all_posts)}")
    print(f"Already resolved: {len(resolved_ids)}")
    print(f"Remaining       : {len(pending)}")
    print(f"Workers         : {n_workers}")
    print(f"CF injection    : {'disabled (--no-playwright)' if ARGS.no_playwright else 'enabled'}")
    print()

    if not pending:
        print("All posts resolved. Nothing to do.")
        return

    # ── Acquire initial cf_clearance before workers start ─────────────────
    if not ARGS.no_playwright:
        global _cf_cookies, _cf_last_refresh
        new_cookies = _acquire_cf_cookies(verbose=True)
        if new_cookies:
            _cf_cookies      = new_cookies
            _cf_last_refresh = time.time()
        print()

    first_write = not Path(OUTPUT_FILE).exists()
    total       = len(pending)
    counts      = {"live": 0, "blocked": 0, "dead": 0, "ph_removed": 0, "app_store": 0}

    work_q   = Queue()
    result_q = Queue()
    for post in pending:
        work_q.put(post)

    # ── Worker threads ────────────────────────────────────────────────────
    def worker(worker_id: int):
        session, profile = create_worker_session(worker_id)
        print(f"  [W{worker_id:02d}] Session ready  profile={profile}")

        last_cf_refresh = time.time()

        while True:
            try:
                post = work_q.get(timeout=3)
            except Empty:
                break

            # Proactively refresh CF cookies every 25 minutes
            if time.time() - last_cf_refresh > CF_COOKIE_REFRESH:
                refresh_cf_cookies_if_needed(session)
                last_cf_refresh = time.time()

            row = resolve_post(post, session)
            result_q.put((worker_id, post["slug"], row))
            work_q.task_done()

            # Jittered delay — irregular timing looks more human to Cloudflare
            time.sleep(random.uniform(DELAY_MIN, DELAY_MAX))

        result_q.put(None)  # sentinel: this worker is done

    # ── Writer thread (sole CSV writer) ───────────────────────────────────
    def writer():
        nonlocal first_write
        batch        = []
        done_count   = 0
        workers_done = 0

        while workers_done < n_workers:
            try:
                item = result_q.get(timeout=2)
            except Empty:
                continue

            if item is None:
                workers_done += 1
                result_q.task_done()
                continue

            worker_id, slug, row = item
            done_count += 1
            status = row["website_status"]

            if status == "live":                 counts["live"] += 1
            elif status.startswith("app_store"): counts["app_store"] += 1
            elif status == "ph_removed":         counts["ph_removed"] += 1
            elif status == "blocked":            counts["blocked"] += 1
            else:                                counts["dead"] += 1

            label_str = f"{status:15s}  {row['website_domain'] or row['website_resolved'][:50]}"
            print(f"  [W{worker_id:02d}] [{done_count:>5}/{total}] {slug[:35]:<35}  {label_str}")

            batch.append(row)
            result_q.task_done()

            if len(batch) >= SAVE_INTERVAL:
                flush(OUTPUT_FILE, batch, first_write)
                first_write = False
                print(f"  ── saved {len(batch)} rows ──")
                batch = []

        if batch:
            flush(OUTPUT_FILE, batch, first_write)

    # ── Launch ────────────────────────────────────────────────────────────
    threads  = [Thread(target=worker, args=(i,), daemon=True) for i in range(n_workers)]
    writer_t = Thread(target=writer, daemon=True)

    t_start = time.time()
    for t in threads:
        t.start()
    writer_t.start()
    for t in threads:
        t.join()
    writer_t.join()
    elapsed = time.time() - t_start

    print()
    print("=" * 55)
    print(f"  URL resolution complete  —  {LABEL}")
    print("=" * 55)
    print(f"  Processed  : {total}")
    print(f"  live       : {counts['live']}  ({counts['live']/total*100:.1f}%)")
    print(f"  app_store  : {counts['app_store']}")
    print(f"  blocked    : {counts['blocked']}")
    print(f"  ph_removed : {counts['ph_removed']}")
    print(f"  dead       : {counts['dead']}")
    print(f"  Time       : {elapsed/60:.1f} min  ({elapsed/total:.2f}s/URL)")
    print(f"  Output     : {OUTPUT_FILE}")
    print("=" * 55)


if __name__ == "__main__":
    main()
