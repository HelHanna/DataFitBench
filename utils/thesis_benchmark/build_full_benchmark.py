"""
Thesis benchmark: combine the 100-paper subset and the new papers into the full benchmark
(benchmark.jsonl), with one requirements format for all papers.

- Papers of the subset (benchmark_subset.jsonl): the QUERY stays exactly as it is, so that
  the retrieval runs on the subset (v4) remain valid; only the requirements are rebuilt
  from the requirement profiles (step 07), in the format of 08_generate_queries.py.
- New papers (08_generate_queries.py --output benchmark_new_papers.jsonl): as they are.

Papers whose active usages in the requirement profiles differ from the usages in the
subset query are reported: their query (usage block) would change, so their v4 runs would
no longer be valid.

Input:  benchmark_subset.jsonl, requirement_profiles.jsonl (step 07),
        benchmark_new_papers.jsonl (step 08)
Output: benchmark.jsonl

Usage
  python utils/thesis_benchmark/build_full_benchmark.py
"""


import os
import sys
import json
import argparse

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "benchmark_construction"))
from query_generation import SKIP_USAGE_DEFAULT, collect_requirements


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subset", default="benchmark_subset.jsonl", help="benchmark of the 100-paper subset")
    ap.add_argument("--profiles", nargs="+", default=["requirement_profiles.jsonl"],
                    help="requirement profiles (output of step 07), one or more files")
    ap.add_argument("--new-papers", default="benchmark_new_papers.jsonl", help="output of step 08")
    ap.add_argument("--output", default="benchmark.jsonl")
    args = ap.parse_args()

    step4 = {}
    for path in args.profiles:
        for r in read_jsonl(path):
            step4[str(r.get("id") or r.get("paper_id"))] = r

    out, missing, changed = [], [], []
    for r in read_jsonl(args.subset):
        pid = r["paper_id"]
        ann = step4.get(pid)
        if ann is None:
            missing.append(pid)
            out.append(r)                      # kept unchanged, see report
            continue
        groups = ann.get("usage_groups", {})
        active = [u for u, g in groups.items() if u not in SKIP_USAGE_DEFAULT and g.get("datasets")]
        if active != r.get("usages"):
            changed.append((pid, r.get("usages"), active))
        out.append({**r, "requirements": collect_requirements(groups, active)})

    n_old = len(out)
    seen = {r["paper_id"] for r in out}
    for r in read_jsonl(args.new_papers):
        if r["paper_id"] not in seen:
            out.append(r)
            seen.add(r["paper_id"])

    with open(args.output, "w", encoding="utf-8") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"{len(out)} papers -> {args.output}  ({n_old} from the subset, {len(out) - n_old} new)")
    if missing:
        print(f"WARNING: {len(missing)} old papers without requirement profiles (requirements left in the format of the subset): {missing[:10]}")
    if changed:
        print(f"WARNING: {len(changed)} old papers have different usages in the requirement profiles -> "
              f"their query/usage block would differ from v4:")
        for pid, old_u, new_u in changed[:20]:
            print(f"  {pid}: subset {old_u} -> profiles {new_u}")
    if not missing and not changed:
        print("OK: all old papers rebuilt, queries unchanged, usages identical.")


if __name__ == "__main__":
    main()
