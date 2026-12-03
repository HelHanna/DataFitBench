"""
Utility: checks on the raw run files that the comparison scripts (evaluation steps 07, 08)
do not report.

  errors      Which errors ended the queries (field "error" of the retrieval results, or
              the *.errors.jsonl logs incl. whether a retry succeeded) and which LLM calls
              failed inside DatasetChat (extra.llm_errors).
  fallback    How often DatasetChat triggered its fallback steps (S2b, S3): number of
              usages for which the Semantic Paper Search Agent / Tag Matching Agent ran.
  repeat      Run-to-run comparison of two runs of the same configuration (e.g. v4 and
              v5) on the papers they share: identical queries, identical returned
              datasets, metric differences with a paired bootstrap interval.
  repeat-all  The same for all main configurations of two result folders.
  profiles    Number of requirement profiles and papers per scorecard.
  pooled      Exact counts of returned and unresolvable dataset IDs per scorecard.
  loops       For queries stopped because of repeated tool calls: what the repeated call
              returned (no results, an error, or results).

Examples
  python utils/check_runs.py errors   "v4_kg/*gpt-oss*kg-s3*.jsonl"
  python utils/check_runs.py fallback "v4_kg/*kg-s2b*.jsonl" "v4_kg/*kg-s3_*.jsonl"
  python utils/check_runs.py repeat-all --a v4 v4_kg --b v5 v5_kg
  python utils/check_runs.py repeat --pred v4/<file>.jsonl v5/<file>.jsonl \\
                                    --scorecards v4/scorecards/<file>.json v5/scorecards/<file>.json
  python utils/check_runs.py loops "v5/*.jsonl"
"""
import os
import re
import sys
import glob
import json
import random
import argparse
from collections import Counter, defaultdict


# ---------------------------------------------------------------- loading
def read_records(path):
    """Prediction files: one JSON object per line (falls back to a JSON list)."""
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()
    try:
        data = json.loads(text)
        if isinstance(data, list):
            return [r for r in data if isinstance(r, dict)]
        if isinstance(data, dict):  # a file with a single record
            return [data]
        return []
    except json.JSONDecodeError:
        pass
    out = []
    for line in text.splitlines():
        line = line.strip()
        if line:
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(r, dict):
                out.append(r)
    return out


def is_error_log(path):
    return bool(re.search(r"\.errors(\.jsonl)?$", os.path.basename(path)))


def expand(patterns, error_logs=False):
    files = []
    for p in patterns:
        hit = sorted(glob.glob(p))
        files += [f for f in hit if os.path.isfile(f) and not f.endswith(".json")
                  and (error_logs or not is_error_log(f))
                  and not re.search(r"\.config$|tool_cache_|summary_|environment_", os.path.basename(f))]
    if not files:
        sys.exit(f"no files match {patterns}")
    return files


def error_type(msg):
    """'TimeoutError: ...' -> 'TimeoutError'; litellm messages keep their first words."""
    if not msg:
        return None
    if isinstance(msg, dict):   # structured error: {"category", "type", "exception", "stage", "message", ...}
        parts = [str(msg[k]) for k in ("category", "type", "exception") if msg.get(k)]
        if msg.get("stage"):
            parts.append(f"stage={msg['stage']}")
        return " | ".join(dict.fromkeys(parts))[:120] or "unknown"
    msg = str(msg)
    head = msg.split(":", 1)[0].strip()
    return head[:80]


def returned_ids(rec):
    pred = rec.get("prediction")
    if not isinstance(pred, dict):
        return {}
    out = {}
    for g in pred.get("usage_groups") or []:
        if isinstance(g, dict):
            out[g.get("usage")] = tuple(d if isinstance(d, str) else json.dumps(d, sort_keys=True)
                                        for d in (g.get("datasets") or []))
    return out


# ---------------------------------------------------------------- errors
def err_text(e):
    if isinstance(e, dict):
        return str(e.get("message") or e.get("exception") or e)[:300]
    return str(e)[:300]


def cmd_errors_log(path, examples):
    """<prediction>.errors.jsonl: one entry per failed attempt (also retried ones)."""
    recs = read_records(path)
    ids = {r.get("id") for r in recs}
    types = Counter(error_type(r) for r in recs)
    print("=" * 100)
    print(os.path.basename(path), f"(error log: {len(recs)} entries for {len(ids)} papers)")
    ex = defaultdict(list)
    for r in recs:
        t = error_type(r)
        if len(ex[t]) < examples:
            ex[t].append((r.get("id"), r.get("attempt"), err_text(r)))
    for t, c in types.most_common():
        print(f"    {t:<70} {c:>4}")
        for pid, att, msg in ex[t]:
            print(f"        e.g. {pid} (attempt {att}): {msg}")
    # did a later attempt succeed? -> look up the final record in the prediction file
    pred = re.sub(r"\.errors(\.jsonl)?$", "", path)
    pred = next((c for c in (pred, pred + ".jsonl") if os.path.isfile(c) and c != path), None)
    if not pred:
        print("    (prediction file not found -> cannot check whether the retries succeeded)")
        return
    final = {r.get("id"): r for r in read_records(pred)}
    ok = sorted(i for i in ids if i in final and (final[i].get("status") or ("error" if final[i].get("error") else "ok")) == "ok")
    failed = sorted(i for i in ids if i in final and i not in ok)
    missing = sorted(i for i in ids if i not in final)
    print(f"    final outcome of these {len(ids)} papers: {len(ok)} ok after retry, {len(failed)} still failed, "
          f"{len(missing)} without a record")
    if failed:
        print(f"      still failed: {', '.join(map(str, failed[:10]))}{' ...' if len(failed) > 10 else ''}")
        st = Counter(final[i].get("status") for i in failed)
        print(f"      their status: {dict(st)}")
    if missing:
        print(f"      no record: {', '.join(map(str, missing[:10]))}{' ...' if len(missing) > 10 else ''}")


def cmd_errors(args):
    for path in expand(args.files, error_logs=True):
        if is_error_log(path):
            cmd_errors_log(path, args.examples)
            continue
        recs = read_records(path)
        n = len(recs)
        status = Counter(r.get("status") or ("error" if r.get("error") else "ok") for r in recs)
        types = Counter(error_type(r.get("error")) for r in recs if r.get("error"))
        examples = defaultdict(list)
        for r in recs:
            t = error_type(r.get("error"))
            if t and len(examples[t]) < args.examples:
                examples[t].append((r.get("id"), err_text(r["error"])))
        llm_err = Counter()
        for r in recs:
            for e in ((r.get("extra") or {}).get("llm_errors") or []):
                llm_err[error_type(e)] += 1
        print("=" * 100)
        print(os.path.basename(path), f"({n} queries)")
        print("  status:", ", ".join(f"{k}: {v} ({100 * v / n:.1f}%)" for k, v in status.most_common()))
        if types:
            print("  queries that ended with an error, by type:")
            for t, c in types.most_common():
                print(f"    {t:<40} {c:>4}  ({100 * c / n:.1f}% of queries)")
                for pid, msg in examples[t]:
                    print(f"        e.g. {pid}: {msg}")
        if llm_err:
            print("  failed LLM calls inside DatasetChat (query may still have an answer):")
            for t, c in llm_err.most_common():
                print(f"    {t:<40} {c:>4}")


# ---------------------------------------------------------------- fallback
def find_key(obj, key, depth=0):
    """first value of `key` anywhere in a nested record (the metrics may sit in 'extra' or one level deeper)"""
    if depth > 4:
        return None
    if isinstance(obj, dict):
        if key in obj:
            return obj[key]
        for v in obj.values():
            r = find_key(v, key, depth + 1)
            if r is not None:
                return r
    elif isinstance(obj, list):
        for v in obj[:50]:
            r = find_key(v, key, depth + 1)
            if r is not None:
                return r
    return None


def count_by_tag(rec, tag):
    by_tag = find_key(rec, "llm_calls_by_tag")
    if isinstance(by_tag, dict):
        return by_tag.get(tag, 0)
    calls = find_key(rec, "llm_calls_log")          # fallback: count the logged calls
    if isinstance(calls, list):
        return sum(1 for c in calls if isinstance(c, dict) and c.get("tag") == tag)
    by_caller = find_key(rec, "tool_calls_by_caller")  # last resort: paper-search tool calls
    if isinstance(by_caller, dict) and tag == "semantic_paper_search":
        return by_caller.get("semantic_paper_search_agent.search", 0)
    return None


def cmd_fallback(args):
    print(f"{'file':<70} {'queries':>7} {'usages':>7} {'paper search':>14} {'tag matching':>14}")
    for path in expand(args.files):
        recs = read_records(path)
        n_q = len(recs)
        n_u = ps = tm = q_ps = n_info = 0
        for r in recs:
            usages = find_key(r, "usages")
            p = count_by_tag(r, "semantic_paper_search")
            if not isinstance(usages, list) or p is None:
                continue
            n_info += 1
            n_u += len(usages)
            ps += p
            tm += count_by_tag(r, "tag_matching") or 0
            q_ps += p > 0
        name = os.path.basename(path)[:70]
        if not n_info:
            keys = sorted(recs[0].keys()) if recs else []
            print(f"{name:<70} {n_q:>7}  no usage/LLM-call info found; top-level keys: {keys}")
            continue
        print(f"{name:<70} {n_info:>7} {n_u:>7} "
              f"{ps:>6} ({100 * ps / n_u:5.1f}%) {tm:>6} ({100 * tm / n_u:5.1f}%)")
        print(f"{'':<70} {'':>7} {'':>7}  queries with paper search: {q_ps} ({100 * q_ps / n_info:.1f}%)")
    print("\nShares are relative to all usages. In S2 the paper search runs for every usage (100%);"
          "\nin S2b/S3 a share close to 100% means S2b behaves almost like S2.")


# ---------------------------------------------------------------- repeat
METRICS = ["has_fully_sufficient_dataset", "pooled_fully_satisfied", "best_single_dataset_score",
           "task_coverage", "domain_coverage", "data_type_coverage", "facets_coverage"]


def fnum(v):
    try:
        return None if v is None else float(v)
    except (TypeError, ValueError):
        return None


def paired_ci(pairs_by_paper, n_boot=2000, seed=0):
    """95% interval of mean(B - A), resampling papers (as in 07_compare_configurations.py)."""
    papers = list(pairs_by_paper)
    rng = random.Random(seed)
    diffs = []
    for _ in range(n_boot):
        s = [rng.choice(papers) for _ in papers]
        d = [b - a for p in s for a, b in pairs_by_paper[p]]
        diffs.append(sum(d) / len(d))
    diffs.sort()
    return diffs[int(0.025 * n_boot)], diffs[int(0.975 * n_boot) - 1]


# file naming of 01_run_retrieval.py (as parsed in 07_compare_configurations.py)
PROVIDER = r"(?:(?:vllm|openai|ollama|anthropic)_)?"
BASELINE_RE = re.compile(r"^" + PROVIDER + r"(?P<model>.+)_(?P<tag>[^_]+)_turns(?P<turns>\d+)"
                         r"_temp(?P<temp>[^_]+)_ctx(?P<ctx>\d+|None)_lim(?P<lim>\d+|free)$")
KG_RE = re.compile(r"^" + PROVIDER + r"(?P<model>.+)_(?P<tag>[^_]+)_kg-(?P<setting>.+)"
                   r"_temp(?P<temp>[^_]+)_ctx(?P<ctx>\d+|None)$")
NON_PRED = re.compile(r"^(tool_cache_.*|.*\.errors|.*\.config|summary_.*|environment_.*|step_.*)$")


def stem(path):
    return os.path.splitext(os.path.basename(path or ""))[0]


def config_key(path):
    """(model, system, setting, temperature, ctx, limit) -- everything except the run tag."""
    s = stem(path)
    m = BASELINE_RE.match(s)
    if m:
        return (m["model"], "baseline", None, m["temp"], m["ctx"], m["lim"])
    m = KG_RE.match(s)
    if m:
        return (m["model"], "kg", m["setting"], m["temp"], m["ctx"], None)
    return None


def is_main(key, ctx):
    model, system, setting, temp, c, lim = key
    if temp != "0" or c != ctx:
        return False
    return lim == "10" if system == "baseline" else setting == "s3"


def find_runs(dirs, ctx):
    """config key -> (prediction file, scorecard file or None), main configuration only."""
    runs = {}
    for d in dirs:
        scorecards = {}
        sc_dirs = {os.path.join(d, "scorecards")}
        if os.path.basename(os.path.normpath(d)).endswith("_kg"):   # e.g. v4_kg -> v4/scorecards
            sc_dirs.add(os.path.join(os.path.normpath(d)[:-3], "scorecards"))
        for sc in [f for x in sorted(sc_dirs) for f in glob.glob(os.path.join(x, "*.json"))]:
            try:
                src = json.load(open(sc, encoding="utf-8")).get("source_file")
            except (json.JSONDecodeError, OSError):
                continue
            scorecards[stem(src)] = sc
        for f in sorted(glob.glob(os.path.join(d, "*"))):
            if not os.path.isfile(f) or NON_PRED.match(stem(f)) or f.endswith(".json"):
                continue
            k = config_key(f)
            if k and is_main(k, ctx):
                if k in runs:
                    print(f"  warning: two runs of {k} in {dirs}, using {os.path.basename(f)}")
                runs[k] = (f, scorecards.get(stem(f)))
    return runs


def compare(pred_a, pred_b, sc_a, sc_b, verbose=True):
    out = {}
    if pred_a and pred_b:
        a, b = ({r.get("id"): r for r in read_records(p)} for p in (pred_a, pred_b))
        shared = sorted(set(a) & set(b))
        out["papers"] = len(shared)
        out["same_query"] = sum(a[i].get("query") == b[i].get("query") for i in shared)
        n_g = same_g = 0
        for i in shared:
            ra, rb = returned_ids(a[i]), returned_ids(b[i])
            for u in set(ra) | set(rb):
                n_g += 1
                same_g += set(ra.get(u, ())) == set(rb.get(u, ()))
        out["same_list"] = 100 * same_g / n_g if n_g else None
        if verbose:
            print(f"Predictions: {len(a)} / {len(b)} queries, {len(shared)} shared papers")
            print(f"  identical query text: {out['same_query']} of {len(shared)}")
            if n_g:
                print(f"  usage groups with the same returned datasets: {same_g} of {n_g} ({out['same_list']:.1f}%)")
            diff_q = [i for i in shared if a[i].get("query") != b[i].get("query")]
            if diff_q:
                print(f"  papers with a different query (first 5): {diff_q[:5]}")
    if sc_a and sc_b:
        sa, sb = (json.load(open(p, encoding="utf-8")) for p in (sc_a, sc_b))
        ea = {(e["paper_id"], e["usage"]): e for e in sa["entries"]}
        eb = {(e["paper_id"], e["usage"]): e for e in sb["entries"]}
        keys = sorted(set(ea) & set(eb))
        papers_b = {k[0] for k in eb}
        out["profiles"] = len(keys)
        out["profiles_differ"] = len([k for k in ea if k[0] in papers_b]) - len(keys)
        if verbose:
            print(f"\nScorecards: {len(ea)} / {len(eb)} profiles, {len(keys)} shared profiles")
            if out["profiles_differ"]:
                print(f"  note: {out['profiles_differ']} profiles of shared papers exist only in run A "
                      "(different annotation/gold file?)")
            print(f"  {'metric':<30} {'run A':>8} {'run B':>8} {'B - A':>8}   95% CI            identical")
        for m in METRICS:
            by_paper = defaultdict(list)
            same = n = 0
            for k in keys:
                va, vb = fnum(ea[k].get(m)), fnum(eb[k].get(m))
                if va is None or vb is None:
                    continue
                by_paper[k[0]].append((va, vb))
                n += 1
                same += va == vb
            if not n:
                continue
            ma = sum(x for v in by_paper.values() for x, _ in v) / n
            mb = sum(y for v in by_paper.values() for _, y in v) / n
            lo, hi = paired_ci(by_paper)
            out[m] = (ma, mb, lo, hi, 100 * same / n)
            if verbose:
                print(f"  {m:<30} {ma:>8.3f} {mb:>8.3f} {mb - ma:>+8.3f}   [{lo:+.3f}, {hi:+.3f}]   "
                      f"{100 * same / n:5.1f}%")
    return out


def cmd_repeat(args):
    compare(*(args.pred or (None, None)), *(args.scorecards or (None, None)))


def cmd_repeat_all(args):
    ra, rb = find_runs(args.a, args.ctx), find_runs(args.b, args.ctx)
    both = sorted(set(ra) & set(rb), key=lambda k: (k[1], k[0]))
    for k in sorted(set(ra) ^ set(rb)):
        side = "A" if k in ra else "B"
        print(f"  only in run {side}: {k[0]} ({k[1]}{'-' + k[2] if k[2] else ''})")
        other = args.b if side == "A" else args.a
        cands = [os.path.basename(f) for d in other for f in glob.glob(os.path.join(d, "*" + k[0] + "*"))
                 if os.path.isfile(f) and (k[1] != "kg" or "_kg-" in f)]
        if cands:
            print("      files of this model in the other run (not the main configuration or other naming):")
            for c in cands[:6]:
                print("        " + c)
        else:
            print(f"      no file of this model in {other}")
    if not both:
        sys.exit("No configuration found in both runs. Check the folders and --ctx.")
    m = "has_fully_sufficient_dataset"
    print(f"\n{'model':<34} {'system':<8} {'papers':>6} {'same query':>10} {'same datasets':>13} "
          f"{'suff. A':>8} {'suff. B':>8} {'B - A [95% CI]':>24} {'same value':>10}")
    for k in both:
        (pa, sa), (pb, sb) = ra[k], rb[k]
        if args.verbose:
            print("\n" + "=" * 100 + f"\n{k}\n  A: {pa}\n  B: {pb}")
        o = compare(pa, pb, sa, sb, verbose=args.verbose)
        q = f"{o.get('same_query', 0)}/{o.get('papers', 0)}"
        lst = f"{o['same_list']:.1f}%" if o.get("same_list") is not None else "n/a"
        if m in o:
            ma, mb, lo, hi, same = o[m]
            met = f"{100 * ma:>7.1f}% {100 * mb:>7.1f}% {100 * (mb - ma):>+6.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}] {same:>9.1f}%"
        else:
            met = "  (no scorecard found)"
        print(f"{k[0]:<34} {k[1]:<8} {o.get('papers', 0):>6} {q:>10} {lst:>13} {met}")
        if o.get("profiles_differ"):
            print(f"{'':<34} note: {o['profiles_differ']} profiles of shared papers differ between the runs")
    print("\nsame query: shared papers with identical query text; same datasets: usage groups with the same set of"
          "\nreturned datasets; suff.: single-dataset sufficiency on the shared profiles; same value: profiles where"
          "\nsufficiency is identical in both runs.")


# ---------------------------------------------------------------- profiles / pooled / loops
def scorecard_files(patterns):
    files = [f for p in patterns for f in sorted(glob.glob(p)) if f.endswith(".json") and os.path.isfile(f)]
    if not files:
        sys.exit(f"No scorecards match {patterns}")
    return files


def cmd_profiles(args):
    """Number of requirement profiles and of papers with at least one profile, per scorecard."""
    seen = Counter()
    for f in scorecard_files(args.files):
        sc = json.load(open(f, encoding="utf-8"))
        ents = sc.get("entries", [])
        papers = {e.get("paper_id") for e in ents}
        seen[(len(ents), len(papers))] += 1
        if args.verbose:
            print(f"{os.path.basename(f)[:80]:<80} profiles {len(ents):>4}  papers {len(papers):>4}")
    print("\nprofiles / papers with >=1 profile  ->  number of scorecards")
    for (n_e, n_p), c in seen.most_common():
        print(f"   {n_e:>5} / {n_p:<5}  ->  {c}")


def _num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def cmd_pooled(args):
    """Exact counts of returned and unresolvable dataset IDs, summed over all profiles of a scorecard."""
    for f in scorecard_files(args.files):
        sc = json.load(open(f, encoding="utf-8"))
        ents = sc.get("entries", [])
        if not ents:
            continue
        keys = sorted({k for e in ents for k, v in e.items() if _num(v)})
        unres = [k for k in keys if "unresolv" in k.lower() and "rate" not in k.lower() and "has" not in k.lower()]
        ret = [k for k in keys if re.search(r"retriev|returned|n_datasets|n_predicted", k.lower())
               and "rate" not in k.lower()]
        name = os.path.basename(f)[:70]
        if not unres or not ret:
            print(f"{name}: no count fields found. Numeric fields of an entry: {keys}")
            continue
        ku, kr = unres[0], ret[0]
        nu = sum(e.get(ku) or 0 for e in ents)
        nr = sum(e.get(kr) or 0 for e in ents)
        print(f"{name:<70} returned {nr:>6} ({kr})  unresolvable {nu:>6} ({ku})  "
              f"share {100 * nu / nr if nr else 0:5.1f}%")


def cmd_loops(args):
    """For queries stopped as tool loop: was the repeated call a search without results?"""
    for path in expand(args.files):
        recs = [r for r in read_records(path) if status(r) == "tool_loop"]
        if not recs:
            continue
        kinds = Counter()
        for r in recs:
            calls = r.get("tool_calls_log") or []
            groups = defaultdict(list)
            for c in calls:
                groups[(c.get("name"), json.dumps(c.get("arguments"), sort_keys=True))].append(c)
            if not groups:
                kinds["no tool calls logged"] += 1
                continue
            rep = max(groups.values(), key=len)
            if any(c.get("error") for c in rep):
                kinds["repeated call returned an error"] += 1
            elif all(c.get("empty_result") for c in rep):
                kinds["repeated search returned no results"] += 1
            else:
                kinds["repeated call returned results"] += 1
        n = len(recs)
        print(f"{os.path.basename(path)[:80]}: {n} queries stopped as tool loop")
        for k, c in kinds.most_common():
            print(f"    {k:<40} {c:>4} ({100 * c / n:.0f}%)")


def status(rec):
    return rec.get("status") or ("error" if rec.get("error") else "ok")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("errors")
    p.add_argument("files", nargs="+", help="prediction files or glob patterns")
    p.add_argument("--examples", type=int, default=2)
    p.set_defaults(fn=cmd_errors)
    p = sub.add_parser("fallback")
    p.add_argument("files", nargs="+", help="DatasetChat prediction files (S2b, S3) or glob patterns")
    p.set_defaults(fn=cmd_fallback)
    p = sub.add_parser("repeat")
    p.add_argument("--pred", nargs=2, metavar=("RUN_A", "RUN_B"), help="two prediction files")
    p.add_argument("--scorecards", nargs=2, metavar=("SC_A", "SC_B"), help="the two scorecards (evaluation step 06)")
    p.set_defaults(fn=cmd_repeat)
    p = sub.add_parser("profiles", help="profiles and papers per scorecard")
    p.add_argument("files", nargs="+", help="scorecards (e.g. \"v5/scorecards/*.json\")")
    p.add_argument("--verbose", action="store_true")
    p.set_defaults(fn=cmd_profiles)
    p = sub.add_parser("pooled", help="exact counts of returned and unresolvable IDs per scorecard")
    p.add_argument("files", nargs="+", help="scorecards")
    p.set_defaults(fn=cmd_pooled)
    p = sub.add_parser("loops", help="what the repeated call of tool-loop queries returned")
    p.add_argument("files", nargs="+", help="prediction files or glob patterns")
    p.set_defaults(fn=cmd_loops)
    p = sub.add_parser("repeat-all", help="pair the main configurations of two result folders automatically")
    p.add_argument("--a", nargs="+", required=True, help="result folder(s) of run A, e.g. v4 v4_kg")
    p.add_argument("--b", nargs="+", required=True, help="result folder(s) of run B, e.g. v5")
    p.add_argument("--ctx", default="32768", help="context window of the main configuration (default 32768)")
    p.add_argument("--verbose", action="store_true", help="print the full comparison per configuration")
    p.set_defaults(fn=cmd_repeat_all)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
