"""
Thesis benchmark: choose replacements for unusable papers.

A selected paper is unusable if it has no ar5iv version (03_extract_paper_sections.py)
or yields no research need (08_generate_queries.py logs it in *.skipped.jsonl). For every
such paper, this script takes the next reserve paper of the SAME publication month, in
the random order of the selection (02_select_papers.py), so the replacement is drawn as
randomly as the original paper. If a month has no reserve left, --fallback names months
of the same distance bin to use instead.

The replacements are then annotated with annotate_replacement_papers.py.

Input:  reserve_papers.jsonl and papers_to_annotate.jsonl (step 02),
        benchmark_new_papers.skipped.jsonl (step 08); --dropped adds papers by ID,
        e.g. papers without an ar5iv version (step 03)

Usage
  python utils/thesis_benchmark/find_replacement_papers.py --dropped 2306.07075 2310.20700
  ... --already-replaced replacement_papers.txt --out replacement_papers_2.txt      (second round)
Output: replacement_papers.txt (one paper ID per line), replacement_paper_dates.json
"""

import os
import json
import argparse
from collections import defaultdict


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selected", nargs="+", default=["reserve_papers.jsonl", "papers_to_annotate.jsonl"],
                    help="reserve and selected papers (output of step 02)")
    ap.add_argument("--to-annotate", default="papers_to_annotate.jsonl", help="papers in use (step 02)")
    ap.add_argument("--dropped", nargs="*", default=[])
    ap.add_argument("--skipped-log", default="benchmark_new_papers.skipped.jsonl", help="written by step 09")
    ap.add_argument("--already-replaced", nargs="*", default=[],
                    help="replacement_papers*.txt of earlier rounds (those papers are in use now)")
    ap.add_argument("--fallback", nargs="*", default=[], metavar="MONTH:M1,M2",
                    help="months to use if a month has no reserve left, e.g. 2023-04:2023-05,2023-06 "
                         "(use months of the SAME distance bin)")
    ap.add_argument("--out", default="replacement_papers.txt")
    ap.add_argument("--dates-out", default="replacement_paper_dates.json")
    args = ap.parse_args()

    dropped = set(args.dropped)
    if args.skipped_log and os.path.exists(args.skipped_log):
        dropped |= {r["paper_id"] for r in read_jsonl(args.skipped_log)}

    # all rows of the selection, per month, in the original random order
    # (rows without "month" -- e.g. papers of the subset -- get the month of their date)
    by_month, info = defaultdict(dict), {}
    for path in args.selected:
        for r in read_jsonl(path):
            month = r.get("month") or (r.get("published_date") or "")[:7]
            if r.get("rank_in_month") is not None:
                by_month[month][r["paper_id"]] = r["rank_in_month"]
            info.setdefault(r["paper_id"], {**r, "month": month})
    in_use = {r["paper_id"] for r in read_jsonl(args.to_annotate)}
    for path in args.already_replaced:
        with open(path, encoding="utf-8") as f:
            in_use |= {l.strip() for l in f if l.strip()}
    fallback = {}
    for spec in args.fallback:
        m, rest = spec.split(":")
        fallback[m] = [x for x in rest.split(",") if x]

    replacements, dates, problems = [], {}, []
    taken = set()
    for pid in sorted(dropped):
        if pid not in info:
            problems.append(f"{pid}: not in the selection files (old benchmark paper?) -> no automatic replacement")
            continue
        month = info[pid]["month"]
        nxt = None
        for m in [month] + fallback.get(month, []):
            cands = sorted(by_month[m].items(), key=lambda kv: kv[1])
            nxt = next((c for c, _ in cands if c not in in_use and c not in dropped and c not in taken), None)
            if nxt is not None:
                break
        if nxt is None:
            problems.append(f"{pid} ({month}): no reserve left -> rerun 02_select_papers.py with a larger --reserve")
            continue
        taken.add(nxt)
        replacements.append((pid, nxt, month if info[nxt]["month"] == month else f"{month}->{info[nxt]['month']}"))
        dates[nxt] = info[nxt]["published_date"]

    with open(args.out, "w", encoding="utf-8") as f:
        f.writelines(f"{new}\n" for _old, new, _m in replacements)
    with open(args.dates_out, "w", encoding="utf-8") as f:
        json.dump(dates, f, indent=1, sort_keys=True)

    print(f"{len(dropped)} dropped papers -> {len(replacements)} replacements ({args.out})")
    for old, new, month in replacements:
        print(f"  {month}: {old} -> {new}  ({info[new].get('title', '')[:70]})")
    for p in problems:
        print("  PROBLEM:", p)


if __name__ == "__main__":
    main()
