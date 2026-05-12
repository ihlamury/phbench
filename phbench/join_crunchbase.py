#!/usr/bin/env python3
"""
Join ph_dataset_final.csv with Crunchbase data on website domain.

Join key: PH website_domain <-> CB domain_normalized

Output:
  data/ph_dataset_cb.csv  — all 288k PH posts + CB columns where matched

Usage:
  python join_crunchbase.py
"""

import sys
import subprocess

for pkg in ("pandas",):
    try:
        __import__(pkg)
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", pkg, "-q"])

import pandas as pd
from pathlib import Path

PH_FILE       = Path("data/ph_dataset_final.csv")
CB_FILE       = Path("data/crunchbase/cb_full.csv")
OUT_FILE      = Path("data/benchmark/ph_dataset_cb_final.csv")
OUT_FEATURED  = Path("data/benchmark/ph_dataset_cb_featured.csv")

# Domains that are platforms/hosts — a PH product living on these is NOT the company.
# Matching these to CB would attribute the platform's funding to the product.
# Suffix matching is used: "webflow.io" blocks "foo.webflow.io" as well as "webflow.io" itself.
PLATFORM_DOMAINS = {
    # Code hosting
    "github.com", "github.io", "gitlab.com", "bitbucket.org",
    # App / game stores
    "apps.apple.com", "play.google.com", "microsoft.com",
    "galaxy.store", "chrome.google.com",
    "store.steampowered.com", "itch.io", "opensea.io",
    # Social / link-in-bio
    "twitter.com", "x.com", "linkedin.com", "facebook.com",
    "instagram.com", "tiktok.com", "reddit.com",
    "t.me", "discord.com", "discord.gg",
    "linktr.ee", "lnk.bio", "beacons.ai", "bio.link",
    "onelink.to", "ow.ly",
    # Website builders / hosting
    "sites.google.com", "wordpress.com", "blogspot.com",
    "wix.com", "squarespace.com", "webflow.io", "webflow.com", "carrd.co",
    "framer.com", "framer.site", "framer.app",
    "notion.so", "notion.site", "notion.com",
    "vercel.app", "netlify.app", "herokuapp.com",
    "replit.co", "replit.app", "replit.dev", "glitch.me",
    "bubble.io", "typedream.com", "super.so",
    "railway.app", "fly.dev", "render.com",
    # Newsletter / content platforms
    "substack.com", "beehiiv.com", "ghost.io", "mailchimp.com", "mailchi.mp",
    # Creative / portfolio
    "behance.net", "dribbble.com", "figma.com",
    "canva.com", "medium.com", "hashnode.com", "dev.to",
    # Developer platforms / registries
    "rapidapi.com", "postman.com", "swagger.io",
    "gitbook.io", "readme.io", "stoplight.io",
    "npmjs.com", "pypi.org", "packagist.org", "rubygems.org",
    "crates.io", "hub.docker.com", "registry.npmjs.org",
    # Collaboration / productivity platforms
    "airtable.com", "asana.com", "atlassian.com", "toptal.com",
    "slack.com", "coda.io", "monday.com",
    "trello.com", "clickup.com", "linear.app",
    # Video / streaming / audio
    "youtube.com", "vimeo.com", "twitch.tv", "soundcloud.com",
    # Crowdfunding / creator monetisation
    "indiegogo.com", "kickstarter.com", "gofundme.com", "patreon.com",
    "ko-fi.com", "buymeacoffee.com", "whop.com",
    # E-commerce / payments platforms
    "amazon.com", "amazon.in", "amazon.co.uk",
    "etsy.com", "shopify.com", "gumroad.com",
    "lemonsqueezy.com", "stripe.com", "paddle.com",
    # Domain parking / registrars
    "hugedomains.com", "godaddy.com", "namecheap.com", "sedo.com",
    "dan.com", "afternic.com", "undeveloped.com", "parkingcrew.com",
    "bodis.com", "above.com", "domainmarket.com",
    # Link shorteners / aggregators
    "shorturl.at", "heylink.me",
    # Big tech / hardware (products hosted under parent domain)
    "meta.com", "google.com", "apple.com",
    "microsoft.com", "amazon.com", "amazon.aws.com",
    "samsung.com", "lg.com", "sony.com", "adobe.com",
    # SaaS platforms (products built on top of these, not the company itself)
    "udemy.com", "tumblr.com", "miro.com", "figma.com",
    "canva.com", "loom.com", "calendly.com", "typeform.com",
    "surveymonkey.com", "mailchimp.com", "hubspot.com",
    "zendesk.com", "intercom.com", "freshdesk.com",
    "atom.com",
    # Misc link shorteners / archives
    "t.co", "bit.ly", "web.archive.org",
    "g2.com", "producthunt.com",
}


def is_platform_domain(domain: str) -> bool:
    """Return True if domain is a platform/host, including subdomains (suffix match)."""
    return any(domain == p or domain.endswith("." + p) for p in PLATFORM_DOMAINS)

# CB columns to bring into the joined dataset (prefixed with cb_)
CB_COLS = {
    "identifier_permalink":   "cb_permalink",
    "name":                   "cb_name",
    "founded_on_value":       "cb_founded_on",
    "category_groups_value":  "cb_categories",
    "location_identifiers_value": "cb_location",
    "num_employees_enum":     "cb_employees",
    "ipo_status":             "cb_ipo_status",
    "operating_status":       "cb_operating_status",
    "num_funding_rounds":     "cb_num_funding_rounds",
    "raised_any_funding":     "cb_raised_any_funding",
    "raised_pre_seed":        "cb_raised_pre_seed",
    "raised_seed":            "cb_raised_seed",
    "raised_angel":           "cb_raised_angel",
    "raised_series_a":        "cb_raised_series_a",
    "raised_series_b":        "cb_raised_series_b",
    "raised_series_c_plus":   "cb_raised_series_c_plus",
    "went_public":            "cb_went_public",
    "first_seed_date":        "cb_first_seed_date",
    "first_series_a_date":    "cb_first_series_a_date",
    "first_series_b_date":    "cb_first_series_b_date",
    "early_stage_total_usd":  "cb_early_stage_total_usd",
    "series_a_total_usd":     "cb_series_a_total_usd",
    "series_b_total_usd":     "cb_series_b_total_usd",
    "total_funding_usd":      "cb_total_funding_usd",
}


def main():
    print("Loading datasets...")
    ph = pd.read_csv(PH_FILE, dtype=str, low_memory=False)
    cb = pd.read_csv(CB_FILE, dtype=str, low_memory=False)
    print(f"  PH : {len(ph):,} posts")
    print(f"  CB : {len(cb):,} companies")

    # Normalize join keys
    # Strip port numbers (e.g. "remento.co:443" → "remento.co")
    raw_domain_keys = ph["website_domain"].fillna("").str.lower().str.strip()
    ph["domain_key"] = raw_domain_keys.str.replace(r":\d+$", "", regex=True)
    port_fixed = (raw_domain_keys.str.contains(r":\d+$", regex=True) &
                  raw_domain_keys.ne("")).sum()
    print(f"  Port-stripped domains  : {port_fixed:,} PH rows (e.g. :443, :80)")
    cb["domain_key"] = cb["domain_normalized"].fillna("").str.lower().str.strip()

    # Null out domain_key for platform/hosting domains (suffix match covers subdomains)
    before_port_fix = ph["domain_key"].ne("").sum()
    blocked_ph = ph["domain_key"].apply(lambda d: bool(d) and is_platform_domain(d))
    blocked_cb = cb["domain_key"].apply(lambda d: bool(d) and is_platform_domain(d))
    print(f"  Blocking {blocked_ph.sum():,} PH posts with platform domains from joining")
    print(f"  Blocking {blocked_cb.sum():,} CB rows with platform domains from joining")
    ph.loc[blocked_ph, "domain_key"] = ""
    cb.loc[blocked_cb, "domain_key"] = ""

    # Drop CB rows with no domain (can't join on empty key)
    cb = cb[cb["domain_key"].ne("")]

    # Deduplicate CB on domain — keep row with highest total_funding_usd
    cb["_funding_sort"] = pd.to_numeric(cb["total_funding_usd"], errors="coerce").fillna(0)
    cb = (cb.sort_values("_funding_sort", ascending=False)
            .drop_duplicates(subset="domain_key", keep="first")
            .drop(columns=["_funding_sort"]))

    # Select and rename CB columns
    cb_keep = ["domain_key"] + [c for c in CB_COLS if c in cb.columns]
    cb_sub  = cb[cb_keep].rename(columns=CB_COLS)

    # Left join PH <- CB
    merged = ph.merge(cb_sub, on="domain_key", how="left")
    merged = merged.drop(columns=["domain_key"])

    # ── Derived column: days from PH launch to Series A ──────────────────────
    merged["createdAt_dt"]         = pd.to_datetime(merged["createdAt"], errors="coerce", utc=True)
    merged["cb_first_series_a_dt"] = pd.to_datetime(merged["cb_first_series_a_date"], errors="coerce", utc=True)
    merged["days_to_series_a"] = (
        (merged["cb_first_series_a_dt"] - merged["createdAt_dt"])
        .dt.days
        .where(merged["cb_first_series_a_dt"].notna() & merged["createdAt_dt"].notna())
    )
    merged = merged.drop(columns=["createdAt_dt", "cb_first_series_a_dt"])

    # ── Summary ───────────────────────────────────────────────────────────────
    total       = len(merged)
    cb_matched  = merged["cb_permalink"].fillna("").ne("").sum()
    funded      = (merged["cb_raised_any_funding"] == "1").sum()
    seed        = (merged["cb_raised_seed"] == "1").sum()
    series_a    = (merged["cb_raised_series_a"] == "1").sum()
    series_b    = (merged["cb_raised_series_b"] == "1").sum()
    series_c    = (merged["cb_raised_series_c_plus"] == "1").sum()
    went_public = (merged["cb_went_public"] == "1").sum()

    # Series A within 18 months of PH launch
    sa_18m = (
        (merged["cb_raised_series_a"] == "1") &
        (merged["days_to_series_a"].notna()) &
        (merged["days_to_series_a"].between(-180, 548))  # -6mo to +18mo window
    ).sum()

    print(f"\n{'='*55}")
    print(f"Total PH posts         : {total:,}")
    print(f"Matched to CB          : {cb_matched:,}  ({cb_matched/total*100:.1f}%)")
    print(f"\nOf {cb_matched:,} matched posts:")
    print(f"  Any funding          : {funded:,}  ({funded/cb_matched*100:.1f}%)")
    print(f"  Seed                 : {seed:,}  ({seed/cb_matched*100:.1f}%)")
    print(f"  Series A             : {series_a:,}  ({series_a/cb_matched*100:.1f}%)")
    print(f"  Series B             : {series_b:,}  ({series_b/cb_matched*100:.1f}%)")
    print(f"  Series C+            : {series_c:,}  ({series_c/cb_matched*100:.1f}%)")
    print(f"  Went public          : {went_public:,}  ({went_public/cb_matched*100:.1f}%)")
    print(f"\n  Series A ±18mo of launch: {sa_18m:,}")
    print(f"\nAs % of ALL {total:,} PH posts:")
    print(f"  Any funding          : {funded/total*100:.2f}%")
    print(f"  Series A             : {series_a/total*100:.2f}%")
    print(f"{'='*55}")

    # Days to Series A distribution (for matched + funded)
    dta = merged["days_to_series_a"].dropna()
    if len(dta):
        print(f"\nDays from PH launch → Series A (n={len(dta):,}):")
        print(f"  Median : {dta.median():.0f} days")
        print(f"  Mean   : {dta.mean():.0f} days")
        print(f"  <0     : {(dta < 0).sum():,}  (funded before PH launch)")
        print(f"  0-180  : {dta.between(0,180).sum():,}  (within 6 months)")
        print(f"  180-540: {dta.between(180,540).sum():,}  (6–18 months)")
        print(f"  540+   : {(dta > 540).sum():,}  (after 18 months)")

    # Save full dataset
    merged.to_csv(OUT_FILE, index=False)
    print(f"\nWritten: {OUT_FILE}  ({len(merged):,} rows, {len(merged.columns)} columns)")

    # Save featured-only subset
    featured = merged[merged["is_featured"] == "1"]
    featured.to_csv(OUT_FEATURED, index=False)
    print(f"Written: {OUT_FEATURED}  ({len(featured):,} rows)")

    # Final summary
    feat_matched  = featured["cb_permalink"].fillna("").ne("").sum()
    feat_sa_18m   = (
        (featured["cb_raised_series_a"] == "1") &
        pd.to_numeric(featured["days_to_series_a"], errors="coerce").between(0, 548)
    ).sum()
    imbalance = len(featured) / feat_sa_18m if feat_sa_18m else float("inf")

    print(f"\n{'='*55}")
    print(f"Total posts              : {total:,}")
    print(f"Featured posts           : {len(featured):,}")
    print(f"CB matched (all posts)   : {cb_matched:,}  ({cb_matched/total*100:.2f}%)")
    print(f"Series A within 18mo     : {sa_18m:,}  (positive class for benchmark)")
    print(f"Class imbalance ratio    : 1 : {imbalance:.0f}  (featured posts)")
    print(f"{'='*55}")


if __name__ == "__main__":
    main()
