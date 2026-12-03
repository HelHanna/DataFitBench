"""
Benchmark construction, step 08: write the benchmark query of every paper.

For every paper with requirement profiles (step 07), an LLM (GPT-5.2) writes ONE
natural-language search query from the title and abstract only; the usages of the
paper's research needs are then appended as a fixed usage block (query_generation.py).

Papers that cannot become a benchmark entry are written to <output stem>.skipped.jsonl
with the reason (not in the paper pool, no abstract, or no usage with datasets). Papers
without a usage with datasets are still written to the benchmark file (with an empty
usage block), so the benchmark keeps all selected papers.

The output file is appended to, and papers already in it are skipped, so the script can
be restarted, or run again for a list of papers only (--ids).

Input:  requirement_profiles.jsonl (output of step 07), paper_pool.jsonl (output of step 01)
Output: benchmark.jsonl: {paper_id, title, usages, query, requirements, token_usage}
        benchmark.skipped.jsonl

Usage
  python benchmark_construction/08_generate_queries.py
  python benchmark_construction/08_generate_queries.py --ids <file with one paper ID per line>
"""
import os
import json
import argparse

from query_generation import call_llm, append_usage, collect_requirements, active_usages


def load(path):
    """{paper_id: record} from a JSONL file (field id or paper_id) or a JSON dict file."""
    with open(path, encoding="utf8") as f:
        if path.endswith(".jsonl"):
            rows = [json.loads(x) for x in f if x.strip()]
            return {str(r.get("id") or r.get("paper_id")): r for r in rows}
        return json.load(f)


def main():
    ap = argparse.ArgumentParser(description="Write the benchmark queries (construction step 08)")
    ap.add_argument("--profiles", default="requirement_profiles.jsonl", help="output of step 07")
    ap.add_argument("--pool", default="paper_pool.jsonl", help="paper pool with abstracts (output of step 01)")
    ap.add_argument("--output", default="benchmark.jsonl")
    ap.add_argument("--model", default="gpt-5.2")
    ap.add_argument("--ids", default=None, help="file with one paper ID per line: only these papers")
    args = ap.parse_args()

    usage = load(args.profiles)
    papers = load(args.pool)
    if args.ids:
        with open(args.ids, encoding="utf8") as f:
            wanted = {l.strip() for l in f if l.strip()}
        usage = {pid: rec for pid, rec in usage.items() if pid in wanted}
        missing = sorted(wanted - set(usage))
        if missing:
            print(f"WARNING: {len(missing)} IDs have no requirement profiles in {args.profiles}: {missing[:10]}")

    done = set(load(args.output)) if os.path.exists(args.output) else set()
    skipped_path = os.path.splitext(args.output)[0] + ".skipped.jsonl"
    already_logged = set(load(skipped_path)) if os.path.exists(skipped_path) else set()
    n_new = n_skipped = 0

    with open(args.output, "a", encoding="utf8") as f, open(skipped_path, "a", encoding="utf8") as f_skip:
        def skip(pid, title, reason):
            nonlocal n_skipped
            if pid in already_logged:
                return
            already_logged.add(pid)
            f_skip.write(json.dumps({"paper_id": pid, "title": title, "reason": reason}, ensure_ascii=False) + "\n")
            n_skipped += 1

        for pid, paper in usage.items():
            if pid in done:
                continue
            title = paper.get("title", "")
            if pid not in papers:
                skip(pid, title, "not in the paper pool")
                continue
            abstract = papers[pid].get("abstract", "")
            if not abstract:
                skip(pid, title, "no abstract")
                continue

            groups = paper.get("usage_groups", {})
            active = active_usages(groups)
            if not active:
                skip(pid, title, "no usage with datasets")

            print(f"[{pid}] {title[:80]}")
            q_result, token_usage = call_llm(title, abstract, args.model)
            record = {
                "paper_id": pid,
                "title": title,
                "usages": active,
                "query": append_usage(q_result["query"], active),
                "requirements": collect_requirements(groups, active),
                "token_usage": token_usage,
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            f.flush()
            n_new += 1

    print(f"{n_new} queries written to {args.output} ({len(done)} were already there); "
          f"{n_skipped} papers logged in {skipped_path}")


if __name__ == "__main__":
    main()
