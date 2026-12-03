"""
Thesis benchmark: add the papers of the 100-paper subset to the list of papers to annotate.

The thesis benchmark was built in two rounds: a first benchmark of 100 papers
(benchmark_subset.jsonl), and the papers selected for the knowledge-cutoff analysis
(benchmark_construction/02_select_papers.py --benchmark benchmark_subset.jsonl). So that
all papers are annotated in the same format, the subset papers are added to the selected
papers (source "existing" / "new"), and steps 03-07 annotate all of them. Duplicates are
removed and the list is sorted by publication date. Title, abstract and publication date
are taken from the paper pool.

Input:  benchmark_subset.jsonl, paper_pool.jsonl (step 01), papers_to_annotate.jsonl (step 02)
Output: papers_to_annotate.jsonl (updated in place)

Usage
  python utils/thesis_benchmark/build_annotation_list.py
"""


import json
import argparse
from collections import Counter


def read_jsonl(path):
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--benchmark", default="benchmark_subset.jsonl", help="papers already in the benchmark")
    ap.add_argument("--pool", default="paper_pool.jsonl", help="output of step 01")
    ap.add_argument("--selected", nargs="+", default=["papers_to_annotate.jsonl"], help="output(s) of step 02")
    ap.add_argument("--out", default="papers_to_annotate.jsonl")
    ap.add_argument("--new-only", action="store_true")
    args = ap.parse_args()

    pool = {str(r.get("id") or r.get("paper_id")).strip(): r for r in read_jsonl(args.pool)}
    out = {}

    if not args.new_only:
        for rec in read_jsonl(args.benchmark):
            pid = str(rec["paper_id"]).strip()
            p = pool.get(pid, {})
            out.setdefault(pid, {"paper_id": pid, "title": p.get("title") or rec.get("title"),
                                 "abstract": p.get("abstract"), "published_date": p.get("published_date"),
                                 "source": "existing"})

    for path in args.selected:
        for rec in read_jsonl(path):
            if rec.get("role") == "reserve":
                continue  # reserves are only used to replace unusable papers
            pid = rec["paper_id"]
            if pid in out:
                continue  # same paper selected by several runs (or already in the benchmark)
            out[pid] = {"paper_id": pid, "title": rec.get("title"), "abstract": rec.get("abstract"),
                        "published_date": rec.get("published_date"), "source": rec.get("source", "new"),
                        **{k: rec[k] for k in ("month", "rank_in_month") if k in rec}}

    rows = sorted(out.values(), key=lambda r: (r["published_date"] or "9999", r["paper_id"]))
    with open(args.out, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    src = Counter(r["source"] for r in rows)
    print(f"{len(rows)} papers -> {args.out}  ({src['existing']} existing, {src['new']} new)")
    missing = [r["paper_id"] for r in rows if not r["published_date"]]
    if missing:
        print(f"WARNING: {len(missing)} papers without publication date: {missing[:5]}")


if __name__ == "__main__":
    main()
