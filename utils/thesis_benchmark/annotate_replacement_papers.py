"""
Thesis benchmark: annotate replacement papers.

Some selected papers turn out to be unusable during annotation, e.g. because ar5iv has
no HTML version of them or because they use no dataset that fits a research need. They
are replaced by reserve papers of the same month (02_select_papers.py lists
the reserves, find_replacement_papers.py picks them). This script annotates the
replacements with construction steps 03-07 and reports which of them are usable.

All step scripts can be stopped and restarted (papers already in their output are
skipped), so nothing is annotated twice: the replacements are appended to the list of
papers to annotate (papers_to_annotate.jsonl, see build_annotation_list.py) and steps 03-07
are run once, in order. Before anything is
rewritten, the script makes backup copies of all files it touches (*.bak_<timestamp>).

Output: replacement_papers_usable.txt (the usable replacements); the queries for them are then
written with 08_generate_queries.py.

Usage (from the repository root)
  python utils/thesis_benchmark/annotate_replacement_papers.py
  python utils/thesis_benchmark/annotate_replacement_papers.py --replacements replacement_papers.txt replacement_papers_2.txt --dry-run
"""

import os
import sys
import json
import shutil
import argparse
import subprocess
from datetime import datetime


CONSTRUCTION = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "benchmark_construction")
SECTIONS_SCRIPT = os.path.join(CONSTRUCTION, "03_extract_paper_sections.py")
STEP_SCRIPTS = [os.path.join(CONSTRUCTION, name) for name in (
    "04_extract_datasets_and_usage.py",
    "05_annotate_dataset_tasks.py",
    "06_group_by_usage.py",
    "07_map_requirements_to_ontology.py",
)]

TO_ANNOTATE = "papers_to_annotate.jsonl"
SECTIONS_FILE = "paper_sections.json"
STEP_OUTPUTS = [
    "paper_datasets_and_usages.json",
    "paper_dataset_annotations.json",
    "usage_groups.jsonl",
    "requirement_profiles.jsonl",
]
SKIP_USAGE = {"data_collection"}   # same rule as 08_generate_queries.py


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def load_any(path):
    """{paper_id: record} from a JSON dict file or a JSONL file (field id/paper_id)."""
    if not os.path.exists(path):
        return {}
    if path.endswith(".jsonl"):
        return {str(r.get("id") or r.get("paper_id")): r for r in read_jsonl(path)}
    with open(path, encoding="utf-8") as f:
        content = f.read().strip()
    return json.loads(content) if content else {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--replacements", nargs="+", default=["replacement_papers.txt"],
                    help="output(s) of find_replacement_papers.py")
    ap.add_argument("--pool", default="paper_pool.jsonl", help="title/abstract/date of the replacements (step 01)")
    ap.add_argument("--dry-run", action="store_true", help="only check and report, run nothing")
    args = ap.parse_args()

    for s in [SECTIONS_SCRIPT] + STEP_SCRIPTS:
        if not os.path.exists(s):
            sys.exit(f"Step script not found: {s}")

    ids = []
    for path in args.replacements:
        with open(path, encoding="utf-8") as f:
            ids += [l.strip() for l in f if l.strip() and l.strip() not in ids]
    pool = load_any(args.pool)
    print(f"{len(ids)} replacement papers")
    not_in_pool = [p for p in ids if p not in pool]
    if not_in_pool:
        sys.exit(f"Not in {args.pool}: {not_in_pool}")

    # ---- 1. append to the list of papers to annotate ----
    existing = {r["paper_id"] for r in read_jsonl(TO_ANNOTATE)}
    new_rows = [{"paper_id": p, "title": pool[p].get("title"), "abstract": pool[p].get("abstract"),
                 "published_date": pool[p].get("published_date"), "source": "replacement"}
                for p in ids if p not in existing]
    if args.dry_run:
        print(f"\n[dry run] would append {len(new_rows)} papers to {TO_ANNOTATE} and run: "
              f"{', '.join(os.path.basename(s) for s in [SECTIONS_SCRIPT] + STEP_SCRIPTS)}")
    else:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        for path in [TO_ANNOTATE, SECTIONS_FILE] + STEP_OUTPUTS:   # safety copies before anything is rewritten
            if os.path.exists(path):
                shutil.copy2(path, f"{path}.bak_{stamp}")
        with open(TO_ANNOTATE, "a", encoding="utf-8") as f:
            for r in new_rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"Appended {len(new_rows)} papers to {TO_ANNOTATE} (backups: *.bak_{stamp})")

        # ---- 2. sections + steps 04-07 (each skips papers that are already done) ----
        for script in [SECTIONS_SCRIPT] + STEP_SCRIPTS:
            print(f"\n{'#' * 70}\n# {os.path.basename(script)}\n{'#' * 70}", flush=True)
            rc = subprocess.run([sys.executable, script]).returncode
            if rc != 0:
                sys.exit(f"{os.path.basename(script)} failed with exit code {rc} -- fix it and run this script again "
                         f"(nothing is appended twice, done papers are skipped).")

    # ---- 3. report ----
    sections = load_any(SECTIONS_FILE)
    no_ar5iv = {p for p in ids if p in sections and sections[p] is None}
    outs = [load_any(p) for p in STEP_OUTPUTS]
    print(f"\n{'=' * 70}\nREPORT\n{'=' * 70}")
    print(f"{'paper':<12} {'04':<4} {'05':<4} {'06':<4} {'07':<4} result")
    usable = []
    for p in ids:
        marks = ["yes" if p in o else "-" for o in outs]
        rec4 = outs[3].get(p)
        if rec4 is None:
            stage = next((i + 1 for i, m in enumerate(marks) if m == "-"), 4)
            if p in no_ar5iv:
                result = "NOT USABLE: no ar5iv version -> replace again"
            elif p not in sections:
                result = "NOT USABLE YET: sections not extracted"
            else:
                result = f"NOT USABLE YET: missing from step {stage + 3:02d} (see that step's log)"
        else:
            active = [u for u, g in (rec4.get("usage_groups") or {}).items()
                      if u not in SKIP_USAGE and g.get("datasets")]
            if active:
                result = f"usable ({', '.join(active)})"
                usable.append(p)
            else:
                result = "NOT USABLE: no usage with datasets -> replace again"
        print(f"{p:<12} {marks[0]:<4} {marks[1]:<4} {marks[2]:<4} {marks[3]:<4} {result}")

    with open("replacement_papers_usable.txt", "w", encoding="utf-8") as f:
        f.writelines(f"{p}\n" for p in usable)
    print(f"\n{len(usable)}/{len(ids)} usable -> replacement_papers_usable.txt")
    if usable and not args.dry_run:
        print("Next: python benchmark_construction/08_generate_queries.py --ids replacement_papers_usable.txt "
              "--output benchmark_new_papers.jsonl")


if __name__ == "__main__":
    main()
