#!/usr/bin/env python3
"""
Recover ph_urls_{LABEL}.csv from GitHub Actions job logs.

Usage:
  python recover_urls_from_logs.py --job 71745465766 --label 2025_Q2
  python recover_urls_from_logs.py --file /path/to/log.txt --label 2025_Q3
  python recover_urls_from_logs.py --job 71745465766 --label 2025_Q2 --repo ihlamury/vc-market
"""

import re
import csv
import subprocess
import argparse
from pathlib import Path

parser = argparse.ArgumentParser()
group = parser.add_mutually_exclusive_group(required=True)
group.add_argument("--job",  help="GitHub Actions job ID")
group.add_argument("--file", help="Path to a locally downloaded log file")
parser.add_argument("--label", required=True, help="Quarter label e.g. 2025_Q3")
parser.add_argument("--repo",  default="ihlamury/vc-market")
ARGS = parser.parse_args()

POSTS_DIR = Path("data/producthunt/posts")
URLS_DIR  = Path("data/producthunt/urls")
URLS_DIR.mkdir(parents=True, exist_ok=True)

# Load log text
if ARGS.file:
    print(f"Reading local file: {ARGS.file}")
    log_text = Path(ARGS.file).read_text(encoding="utf-8", errors="replace")
else:
    print(f"Fetching log for job {ARGS.job}...")
    result = subprocess.run(
        ["gh", "api", f"repos/{ARGS.repo}/actions/jobs/{ARGS.job}/logs"],
        capture_output=True, text=True
    )
    if result.returncode != 0:
        raise SystemExit(f"gh api failed: {result.stderr}")
    log_text = result.stdout

print(f"  Log size: {len(log_text):,} chars")

# Parse log lines: [W##] [####/####] slug   status   url
pattern = re.compile(r'\[W\d+\]\s+\[[ \d]+/\d+\]\s+(\S+)\s+(\S+)\s+(\S+)')
parsed = {}  # slug -> url (last occurrence wins in case of dupes)
for line in log_text.splitlines():
    m = pattern.search(line)
    if not m:
        continue
    slug, status, url = m.group(1), m.group(2), m.group(3)
    parsed[slug] = url

print(f"  Parsed {len(parsed):,} unique slugs from log")

# Build slug -> id lookup from posts CSV
posts_path = POSTS_DIR / f"ph_posts_{ARGS.label}.csv"
if not posts_path.exists():
    raise SystemExit(f"Posts file not found: {posts_path}")

slug_to_id = {}
with open(posts_path, newline="", encoding="utf-8") as f:
    for row in csv.DictReader(f):
        if row.get("slug"):
            slug_to_id[row["slug"]] = row["id"]

print(f"  Posts CSV: {len(slug_to_id):,} slugs")

# Build output rows
rows = []
missing_id = 0
for slug, url in parsed.items():
    post_id = slug_to_id.get(slug, "")
    if not post_id:
        missing_id += 1
    rows.append({"id": post_id, "slug": slug, "website_resolved": url})

if missing_id:
    print(f"  Warning: {missing_id} slugs not found in posts CSV (truncated slugs in log?)")

# Write CSV
out_path = URLS_DIR / f"ph_urls_{ARGS.label}.csv"
with open(out_path, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=["id", "slug", "website_resolved"])
    w.writeheader()
    w.writerows(rows)

print(f"\nDone. {len(rows):,} rows → {out_path}")
print(f"Coverage: {len(rows):,} / {len(slug_to_id):,} posts ({len(rows)/len(slug_to_id)*100:.1f}%)")
