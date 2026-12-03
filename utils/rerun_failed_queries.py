"""
Utility: rerun the queries that failed because of the infrastructure.

Infrastructure errors (MCP server, connection, rate limits) are retried during a run; a
query that still fails is recorded with status "error". This script reruns such queries
without touching the others.

  collect   For every prediction file, find the queries whose final record has status
            "error" with an infrastructure error (MCPError, ConnectError, CancelledError,
            ToolInfraError, category "infra", ...; model errors such as an invalid tool
            call are kept unless --all-errors). Writes <out-dir>/<prediction stem>.rerun.jsonl
            with the matching benchmark entries, which can be run with
            benchmark_evaluation/01_run_retrieval.py (--benchmark <file> --out-dir <rerun dir>).
            With --remove-from-predictions, the failed records are instead moved out of the
            prediction file (backup <file>.bak), so that a normal restart of the run, which
            skips every paper already in its output file, reruns exactly these papers.
  merge     Put the records of a rerun into the original prediction files: for every file
            in --rerun-dir, the file with the same name in --target-dir is updated; each
            rerun record replaces the old record of that paper, all others stay unchanged.
            Rerun records that failed again are not used unless --keep-errors.
            Backup: <file>.bak (.bak2, ... if a backup exists already).

Examples
  python utils/rerun_failed_queries.py collect --benchmark benchmark_subset.jsonl \\
      --pred "v4_kg/*gpt-oss*kg-s3*" --dry-run
  python utils/rerun_failed_queries.py merge --rerun-dir v4_kg_rerun --target-dir v4_kg
"""
import os
import re
import sys
import glob
import json
import shutil
import argparse
from collections import Counter

INFRA_EXCEPTIONS = {"MCPError", "ConnectError", "CancelledError", "ToolInfraError", "ReadTimeout",
                    "ConnectTimeout", "TimeoutError", "RemoteProtocolError", "HfHubHTTPError",
                    "ServiceUnavailableError", "APIConnectionError"}
INFRA_TEXT = re.compile(r"Server returned an error response|ConnectError|Cancelled via cancel scope|"
                        r"429|Too Many Requests|timed out|Connection (reset|refused|aborted)", re.I)


def read_jsonl(path):
    out = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(r, dict):
                out.append(r)
    return out


def paper_id(rec):
    for k in ("paper_id", "id", "arxiv_id"):
        if rec.get(k) is not None:
            return str(rec[k])
    return None


def status(rec):
    return rec.get("status") or ("error" if rec.get("error") else "ok")


def is_infra(err):
    if not err:
        return False
    if isinstance(err, dict):
        if err.get("category") == "infra":
            return True
        if err.get("exception") in INFRA_EXCEPTIONS or err.get("type") in ("mcp_error", "mcp_tool_infra"):
            return True
        text = " ".join(str(err.get(k, "")) for k in ("message", "exception", "type"))
    else:
        text = str(err)
        if text.split(":", 1)[0].strip() in INFRA_EXCEPTIONS:
            return True
    return bool(INFRA_TEXT.search(text))


def prediction_files(patterns):
    files = []
    for p in patterns:
        for f in sorted(glob.glob(p)):
            b = os.path.basename(f)
            if (os.path.isfile(f) and f.endswith(".jsonl") and not re.search(r"\.errors\.jsonl$", b)
                    and not b.startswith(("tool_cache_", "summary_", "environment_"))
                    and not b.endswith((".summary.jsonl", ".rerun.jsonl"))):
                files.append(f)
    if not files:
        sys.exit(f"No prediction files match {patterns}")
    return files


def main_collect(argv=None):
    ap = argparse.ArgumentParser(prog="rerun_failed_queries.py collect")
    ap.add_argument("--benchmark", required=True,
                    help="benchmark file with the queries (e.g. benchmark.jsonl); every paper keeps its line unchanged")
    ap.add_argument("--pred", nargs="+", required=True, help="prediction files or glob patterns (in quotes)")
    ap.add_argument("--out-dir", default="rerun", help="folder for the rerun benchmark files (default: rerun)")
    ap.add_argument("--all-errors", action="store_true", help="also select model errors (status error of any kind)")
    ap.add_argument("--remove-from-predictions", action="store_true",
                    help="move the failed records out of the prediction files (backup <file>.bak)")
    ap.add_argument("--dry-run", action="store_true", help="only report, write nothing")
    args = ap.parse_args(argv)

    bench = read_jsonl(args.benchmark)
    by_id = {paper_id(r): r for r in bench}
    if not by_id or None in by_id:
        sys.exit(f"Could not read paper ids from {args.benchmark} (expected a field 'paper_id' or 'id').")
    if "query" not in bench[0]:
        print(f"⚠️  {args.benchmark} has no field 'query' -- is this really the benchmark file the runner reads?")
    print(f"Benchmark: {args.benchmark} ({len(by_id)} papers)\n")

    os.makedirs(args.out_dir, exist_ok=True)
    total = 0
    for path in prediction_files(args.pred):
        recs = read_jsonl(path)
        failed = [r for r in recs if status(r) == "error" and (args.all_errors or is_infra(r.get("error")))]
        model_err = [r for r in recs if status(r) == "error" and r not in failed]
        name = os.path.basename(path)
        if not failed:
            extra = f" ({len(model_err)} model errors kept)" if model_err else ""
            print(f"{name}: nothing to rerun{extra}")
            continue
        ids = sorted({paper_id(r) for r in failed})
        missing = [i for i in ids if i not in by_id]
        kinds = Counter((r.get("error") or {}).get("exception") if isinstance(r.get("error"), dict)
                        else str(r.get("error")).split(":", 1)[0] for r in failed)
        print(f"{name}: {len(ids)} papers to rerun ({dict(kinds)})"
              + (f", {len(model_err)} model errors kept" if model_err else ""))
        print(f"    {', '.join(ids)}")
        if missing:
            print(f"    ⚠️  not in the benchmark file, skipped: {missing}")
        total += len(ids) - len(missing)
        if args.dry_run:
            continue

        stem = os.path.splitext(name)[0]
        out = os.path.join(args.out_dir, f"{stem}.rerun.jsonl")
        with open(out, "w", encoding="utf-8") as f:
            for i in ids:
                if i in by_id:
                    f.write(json.dumps(by_id[i], ensure_ascii=False) + "\n")
        print(f"    -> {out}")

        if args.remove_from_predictions:
            bak = path + ".bak"
            if os.path.exists(bak):
                sys.exit(f"    ❌ {bak} already exists -- not overwriting the backup. Remove it first.")
            shutil.copy2(path, bak)
            drop = set(ids)
            kept = [r for r in recs if not (paper_id(r) in drop and status(r) == "error")]
            with open(path, "w", encoding="utf-8") as f:
                for r in kept:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
            print(f"    removed {len(recs) - len(kept)} failed records from the prediction file (backup: {bak})")

    print(f"\n{total} papers to rerun in total."
          + ("" if args.dry_run else f" Benchmark files in '{args.out_dir}/'."))
    if not args.remove_from_predictions and not args.dry_run and total:
        print("Note: the failed records are still in the prediction files. If your runner skips every id that is "
              "already in its output file, rerun with --remove-from-predictions (makes a .bak backup).")


def main_merge(argv=None):
    ap = argparse.ArgumentParser(prog="rerun_failed_queries.py merge")
    ap.add_argument("--rerun-dir", required=True)
    ap.add_argument("--target-dir", required=True)
    ap.add_argument("--keep-errors", action="store_true", help="also take rerun records that failed again")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)

    files = [f for f in sorted(glob.glob(os.path.join(args.rerun_dir, "*.jsonl")))
             if not re.search(r"\.errors\.jsonl$|^tool_cache_|^summary_|^environment_", os.path.basename(f))]
    if not files:
        sys.exit(f"No prediction files in {args.rerun_dir}")
    for f in files:
        name = os.path.basename(f)
        target = os.path.join(args.target_dir, name)
        if not os.path.exists(target):
            print(f"{name}: no file with this name in {args.target_dir} -> skipped")
            continue
        new = {r["id"]: r for r in read_jsonl(f) if r.get("id") is not None}
        old = read_jsonl(target)
        old_ids = {r.get("id") for r in old}
        use = {i: r for i, r in new.items() if args.keep_errors or status(r) != "error"}
        failed_again = sorted(set(new) - set(use))
        unknown = sorted(set(use) - old_ids)
        print(f"{name}: {len(new)} rerun records | new status: {dict(Counter(status(r) for r in new.values()))}")
        if failed_again:
            print(f"    failed again, old record kept: {failed_again}")
        if unknown:
            print(f"    ⚠️  not in the original file, appended: {unknown}")
        merged = [use.get(r.get("id"), r) for r in old] + [use[i] for i in unknown]
        before = Counter(status(r) for r in old)
        after = Counter(status(r) for r in merged)
        print(f"    status before: {dict(before)}  ->  after: {dict(after)}")
        if args.dry_run:
            continue
        bak = target + ".bak"
        n = 1
        while os.path.exists(bak):   # never overwrite an existing backup (e.g. from collect_failed.py)
            n += 1
            bak = f"{target}.bak{n}"
        shutil.copy2(target, bak)
        with open(target, "w", encoding="utf-8") as out:
            for r in merged:
                out.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"    -> {target} updated (backup: {bak})")
    print("\nThen rescore: benchmark_evaluation/run_scoring_and_analyses.py (steps 05-08).")


if __name__ == "__main__":
    cmds = {"collect": main_collect, "merge": main_merge}
    if len(sys.argv) < 2 or sys.argv[1] not in cmds:
        sys.exit(__doc__)
    cmds[sys.argv[1]](sys.argv[2:])
