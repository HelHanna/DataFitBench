"""
Utility: check the publication dates of the benchmark papers (for RQ4).

For every paper in the benchmark JSONL this script collects up to three dates:
  arxiv_id_month   month encoded in the arXiv ID itself (2402.07625 -> 2024-02);
                   always available offline, = month of the FIRST arXiv submission
  hf_published_at  `published_at` from the Hugging Face paper page
                   (what 08_analyse_research_questions.py --fetch-paper-dates uses)
  hf_submitted_at  date the paper was submitted to HF Daily Papers (HF upload) -- NOT used
  arxiv_v1         date of version 1 from the official arXiv API (--arxiv)

and checks them against each other. It then writes
  paper_dates.json         {paper_id: "YYYY-MM-DD"}  -> input of the RQ4 analysis (--paper-dates)
  paper_dates_check.csv    all dates per paper + flags, for inspection / appendix
and prints the date distribution and, if model_cutoffs.json exists, how many papers
fall before / after each model's cutoff.

Usage
  python utils/check_paper_dates.py --benchmark benchmark_subset.jsonl
  python utils/check_paper_dates.py --benchmark benchmark_subset.jsonl --arxiv
  python utils/check_paper_dates.py ... --source arxiv      # use the arXiv v1 date in paper_dates.json
  python utils/check_paper_dates.py ... --out results/paper_dates.json --model-cutoffs model_cutoffs.json
"""

import os
import re
import csv
import sys
import json
import time
import argparse
import xml.etree.ElementTree as ET
from collections import Counter

import requests

ARXIV_ID_RE = re.compile(r"^(\d{2})(\d{2})\.\d{4,5}(v\d+)?$")
ARXIV_API = "https://export.arxiv.org/api/query"
ATOM = "{http://www.w3.org/2005/Atom}"


def read_jsonl(path):
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def arxiv_id_month(pid):
    """2402.07625 -> '2024-02' (new-style arXiv IDs since 2007), else None."""
    m = ARXIV_ID_RE.match(pid)
    if not m:
        return None
    yy, mm = int(m.group(1)), int(m.group(2))
    if not 1 <= mm <= 12:
        return None
    return f"{2000 + yy:04d}-{mm:02d}"


def iso_date(value):
    if value is None:
        return None
    return value.date().isoformat() if hasattr(value, "date") else str(value)[:10]


# ------------------------------------------------------------
# Hugging Face
# ------------------------------------------------------------

def fetch_hf(pids):
    from huggingface_hub import HfApi
    api = HfApi(token=os.getenv("HF_TOKEN"))
    out = {}
    for i, pid in enumerate(pids, start=1):
        try:
            info = api.paper_info(pid)
            out[pid] = {"hf_published_at": iso_date(getattr(info, "published_at", None)),
                        "hf_submitted_at": iso_date(getattr(info, "submitted_at", None)),
                        "hf_error": None}
        except Exception as e:
            out[pid] = {"hf_published_at": None, "hf_submitted_at": None,
                        "hf_error": f"{type(e).__name__}: {str(e)[:120]}"}
        if i % 25 == 0:
            print(f"  HF: {i}/{len(pids)}")
    return out


# ------------------------------------------------------------
# arXiv API (authoritative v1 date)
# ------------------------------------------------------------

def fetch_arxiv(pids, batch=100, pause=3.0):
    """<published> of an arXiv Atom entry = submission date of version 1."""
    out = {}
    ids = [p for p in pids if ARXIV_ID_RE.match(p)]
    for start in range(0, len(ids), batch):
        chunk = ids[start:start + batch]
        try:
            r = requests.get(ARXIV_API, params={"id_list": ",".join(chunk), "max_results": len(chunk)},
                             timeout=60)
            r.raise_for_status()
            root = ET.fromstring(r.text)
            for entry in root.findall(f"{ATOM}entry"):
                id_url = entry.findtext(f"{ATOM}id") or ""
                pub = entry.findtext(f"{ATOM}published")
                m = re.search(r"abs/([^v/]+)(v\d+)?$", id_url)
                if m and pub:
                    out[m.group(1)] = pub[:10]
        except Exception as e:
            print(f"  arXiv batch {start // batch + 1} failed: {type(e).__name__}: {e}")
        print(f"  arXiv: {min(start + batch, len(ids))}/{len(ids)}")
        time.sleep(pause)  # arXiv asks for >= 3 s between requests
    return out


# ------------------------------------------------------------
# main
# ------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description="Check publication dates of the benchmark papers.")
    ap.add_argument("--benchmark", default="benchmark.jsonl")
    ap.add_argument("--out", default="paper_dates.json",
                    help="paper_dates.json for the RQ4 analysis (default there: paper_dates.json)")
    ap.add_argument("--csv", default="paper_dates_check.csv")
    ap.add_argument("--arxiv", action="store_true", help="also fetch the v1 date from the arXiv API")
    ap.add_argument("--source", choices=["hf", "arxiv"], default="hf",
                    help="which date goes into paper_dates.json (hf = what the RQ4 analysis would fetch)")
    ap.add_argument("--model-cutoffs", default="model_cutoffs.json")
    args = ap.parse_args()
    if args.source == "arxiv" and not args.arxiv:
        sys.exit("--source arxiv needs --arxiv")

    papers = {}
    for rec in read_jsonl(args.benchmark):
        pid = str(rec["paper_id"]).strip()
        papers.setdefault(pid, rec.get("title", "").replace("\n", " ").replace("  ", " "))
    pids = sorted(papers)
    print(f"{len(pids)} unique papers in {args.benchmark}")

    print("Fetching Hugging Face paper pages ...")
    hf = fetch_hf(pids)
    arx = {}
    if args.arxiv:
        print("Fetching arXiv v1 dates ...")
        arx = fetch_arxiv(pids)

    rows, dates = [], {}
    for pid in pids:
        h = hf[pid]
        id_month = arxiv_id_month(pid)
        v1 = arx.get(pid)
        used = v1 if args.source == "arxiv" else h["hf_published_at"]

        flags = []
        if used is None:
            flags.append("no_date")
        if id_month and h["hf_published_at"] and h["hf_published_at"][:7] != id_month:
            flags.append("hf_month_differs_from_arxiv_id")
        if v1 and h["hf_published_at"] and v1 != h["hf_published_at"]:
            flags.append("hf_differs_from_arxiv_v1")
        if id_month is None:
            flags.append("not_a_new_style_arxiv_id")
        if h["hf_error"]:
            flags.append("hf_error")

        if used:
            dates[pid] = used
        rows.append({"paper_id": pid, "title": papers[pid], "arxiv_id_month": id_month,
                     "hf_published_at": h["hf_published_at"], "hf_submitted_at": h["hf_submitted_at"],
                     "arxiv_v1": v1, "used": used, "flags": ";".join(flags), "hf_error": h["hf_error"]})

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(dates, f, indent=1, sort_keys=True)
    with open(args.csv, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    # ---------- report ----------
    flag_counts = Counter(fl for r in rows for fl in r["flags"].split(";") if fl)
    print(f"\nDates found: {len(dates)}/{len(pids)}  (source: {args.source})")
    for fl, n in flag_counts.most_common():
        print(f"  {fl:<35} {n}")
    for r in rows:
        if any(x in r["flags"] for x in ("differs", "no_date")):
            print(f"    {r['paper_id']}: id_month={r['arxiv_id_month']} hf={r['hf_published_at']} "
                  f"v1={r['arxiv_v1']} hf_upload={r['hf_submitted_at']}  [{r['flags']}]")

    # fall back to the ID month for the distribution, so it is complete even offline
    per_year = Counter((dates.get(p) or arxiv_id_month(p) or "unknown")[:4] for p in pids)
    print("\nPapers per year:")
    for y in sorted(per_year):
        print(f"  {y}: {per_year[y]}")

    if os.path.exists(args.model_cutoffs):
        with open(args.model_cutoffs, "r", encoding="utf-8") as f:
            cutoffs = json.load(f)
        print(f"\nBefore / after cutoff (rule of the RQ4 analysis: date < cutoff = before), {len(dates)} dated papers:")
        for model, cut in sorted(cutoffs.items(), key=lambda kv: kv[1]):
            before = sum(1 for d in dates.values() if d < cut)
            print(f"  {model:<35} cutoff {cut}:  before {before:>4}   after {len(dates) - before:>4}")

    print(f"\nWritten: {args.out}, {args.csv}")


if __name__ == "__main__":
    main()
