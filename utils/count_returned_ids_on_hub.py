"""
Utility: how many of the dataset IDs a model returned exist on the Hugging Face Hub?
(table "returned IDs exist on the Hub" of the thesis)

Every returned ID is classified with the result of benchmark_evaluation/02_characterise_datasets.py,
which looked each ID up on the Hub:
  exists          characterised by step 02 (the dataset exists and has metadata)
  <bucket>        failed in step 02, grouped with step 02's own bucket_of(), e.g. not found
                  on the Hub, a model/space instead of a dataset, an invalid ID, gated,
                  technical error
  not checked     the ID never went through step 02 (e.g. a run added after step 02)
--simple merges the buckets into: exists / does not exist (hallucinated) / model or space.

Counts are per returned ID occurrence (one ID returned for two usages counts twice) and,
in the CSV, also per unique ID per model. All numbers are computed directly from the files.

Usage
  python utils/count_returned_ids_on_hub.py --predictions "v5/vllm_*_temp0_ctx32768_lim10.jsonl" --simple
Output: returned_ids_on_hub.md / .csv / .tex
"""

import os
import re
import csv
import sys
import glob
import json
import argparse
import importlib
from collections import Counter, OrderedDict

EVAL_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "benchmark_evaluation")
sys.path.insert(0, EVAL_DIR)


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:
                    continue


def iter_dataset_names(value):
    """Same flattening as evaluation steps 02 and 05: nested lists, bare strings, ignores the rest."""
    if isinstance(value, str):
        if value.strip():
            yield value.strip()
    elif isinstance(value, (list, tuple, set)):
        for item in value:
            yield from iter_dataset_names(item)


def load_failures(path):
    """dataset -> record (JSONL with 'dataset', or a JSON dict {dataset: record})."""
    if path.endswith(".jsonl"):
        return {r["dataset"]: r for r in read_jsonl(path) if isinstance(r, dict) and r.get("dataset")}
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, dict):
        return {k: (v if isinstance(v, dict) else {"category": v}) for k, v in data.items()}
    return {r["dataset"]: r for r in data if isinstance(r, dict) and r.get("dataset")}


def bucket_labels(module):
    """Finds the list of (bucket, label) pairs of step 02 (the one containing 'errors')."""
    for name in dir(module):
        val = getattr(module, name)
        if isinstance(val, (list, tuple)) and val and all(
                isinstance(x, tuple) and len(x) == 2 and all(isinstance(y, str) for y in x) for x in val):
            if any(x[0] == "errors" for x in val):
                return OrderedDict(val)
    return OrderedDict()


def clean_label(label):
    return re.sub(r"[^\w\s()/.,:+-]", "", label).strip()


def model_name(path):
    stem = os.path.splitext(os.path.basename(path))[0]
    stem = re.sub(r"^(vllm|openai|ollama|anthropic)_", "", stem)
    stem = re.sub(r"_(v\d+|main)_turns.*$", "", stem)
    return stem.split("_", 1)[1] if "_" in stem else stem


def tex_escape(s):
    rep = {"&": r"\&", "%": r"\%", "_": r"\_", "#": r"\#", "$": r"\$"}
    return "".join(rep.get(c, c) for c in s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--predictions", nargs="+", required=True, help="retrieval results of step 01 (globs allowed)")
    ap.add_argument("--annotations", default="returned_datasets/dataset_characterisations.jsonl",
                    help="characterised datasets of step 02 (JSONL with 'dataset')")
    ap.add_argument("--failures", default="returned_datasets/dataset_lookup_failures.jsonl",
                    help="IDs that step 02 could not resolve, with their failure category")
    ap.add_argument("--exclude-models", nargs="*", default=[])
    ap.add_argument("--simple", action="store_true",
                    help="three columns: exists / does not exist (hallucinated) / model or space instead of dataset")
    ap.add_argument("--errors-as", choices=["exists", "separate"], default="exists",
                    help="--simple: count IDs whose lookup failed for technical reasons as existing (default) or separately")
    ap.add_argument("--out", default="returned_ids_on_hub")
    args = ap.parse_args()

    os.environ.setdefault("OPENAI_API_KEY", "unused")   # step 02 creates an OpenAI client on import
    step6 = importlib.import_module("02_characterise_datasets")
    labels = bucket_labels(step6)
    annotated = {r["dataset"] for r in read_jsonl(args.annotations) if isinstance(r, dict) and r.get("dataset")}
    failures = load_failures(args.failures)
    print(f"step 02: {len(annotated)} annotated datasets, {len(failures)} failures, "
          f"{len(labels)} failure buckets: {list(labels)}")

    files = sorted({p for pat in args.predictions for p in glob.glob(pat)})
    files = [f for f in files if not re.search(r"(tool_cache_|\.errors|\.config|summary_)", os.path.basename(f))]
    if not files:
        sys.exit("no prediction files matched")

    rows, cats_seen = [], Counter()
    for path in files:
        model = model_name(path)
        if model in args.exclude_models:
            continue
        occ, uniq = Counter(), {}
        for rec in read_jsonl(path):
            pred = rec.get("prediction")
            groups = pred.get("usage_groups") if isinstance(pred, dict) else None
            if not isinstance(groups, list):
                continue
            for g in groups:
                if not isinstance(g, dict):
                    continue
                for ds in iter_dataset_names(g.get("datasets")):
                    if ds in annotated:
                        cat = "exists"
                    elif ds in failures:
                        cat = step6.bucket_of(failures[ds].get("category", "")) or "other"
                    else:
                        cat = "not checked"
                    occ[cat] += 1
                    uniq[ds] = cat
        uniq_c = Counter(uniq.values())
        cats_seen.update(occ)
        rows.append({"model": model, "file": os.path.basename(path), "occ": occ, "uniq": uniq_c,
                     "n_occ": sum(occ.values()), "n_uniq": len(uniq)})

    if args.simple:
        def simple(cat):
            lab = (labels.get(cat, "") + " " + cat).lower()
            if cat == "exists":
                return "exists"
            if cat == "errors":
                return "exists" if args.errors_as == "exists" else "errors"
            if cat == "not checked":
                return "not checked"
            if "model/space" in lab or "wrong_repo" in lab or "repo_type" in lab:
                return "model_space"
            return "hallucinated"
        n_errors = {r["model"]: r["occ"]["errors"] for r in rows}
        for r in rows:
            for k in ("occ", "uniq"):
                merged = Counter()
                for c, n in r[k].items():
                    merged[simple(c)] += n
                r[k] = merged
        cats_seen = Counter()
        for r in rows:
            cats_seen.update(r["occ"])
        labels = OrderedDict([("hallucinated", "Does not exist (hallucinated)"),
                              ("model_space", "Model or space, not a dataset"),
                              ("errors", "Lookup failed (technical)")])
    order = ["exists"] + [b for b in labels if b in cats_seen] + \
            sorted(c for c in cats_seen if c not in labels and c not in ("exists", "not checked")) + \
            (["not checked"] if "not checked" in cats_seen else [])
    names = {c: ("Exists on the Hub" if c == "exists" else clean_label(labels.get(c, c))) for c in order}

    def pct(n, d):
        return f"{100 * n / d:.1f}" if d else "n/a"

    # ---- CSV (all counts) ----
    with open(args.out + ".csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "file", "returned_ids", "unique_ids"]
                   + [f"returned:{c}" for c in order] + [f"unique:{c}" for c in order])
        for r in rows:
            w.writerow([r["model"], r["file"], r["n_occ"], r["n_uniq"]]
                       + [r["occ"][c] for c in order] + [r["uniq"][c] for c in order])

    # ---- markdown (console-friendly) ----
    md = ["| model | returned IDs | " + " | ".join(names[c] + " (%)" for c in order) + " |",
          "|---|---|" + "---|" * len(order)]
    for r in rows:
        md.append(f"| {r['model']} | {r['n_occ']} | " + " | ".join(pct(r["occ"][c], r["n_occ"]) for c in order) + " |")
    with open(args.out + ".md", "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    print("\n".join(md))

    # ---- LaTeX ----
    if args.simple:
        err_txt = ""
        if args.errors_as == "exists" and any(n_errors.values()):
            tot = sum(n_errors.values())
            err_txt = (f" \\emph{{Exists on the Hub}} includes {tot} returned IDs whose lookup failed for "
                       f"technical reasons and that are assumed to exist.")
        caption = ("Dataset IDs returned by each model, checked against the Hugging Face Hub. "
                   "\\emph{Exists on the Hub}: the ID is an existing dataset repository. "
                   "\\emph{Does not exist (hallucinated)}: no dataset with this ID exists -- the "
                   "organisation or the repository is unknown, the ID resembles an existing one "
                   "(e.g.\\ a wrong organisation), or it is a bare dataset name instead of a Hub ID. "
                   "\\emph{Model or space}: the ID exists on the Hub, but as a model or space, not as a "
                   "dataset." + err_txt + " IDs are counted per occurrence (an ID returned for two usages "
                   "counts twice).")
    else:
        caption = ("Existence of the dataset IDs returned by each model on the Hugging Face Hub. "
                   "Each returned ID was looked up on the Hub; \\emph{exists on the Hub}: the ID is a dataset "
                   "repository with metadata; the other columns give the reason why it is not, using the "
                   "categories of the lookup step. IDs counted per occurrence (an ID returned for two usages "
                   "counts twice).")
    cols = "l" + "r" * (1 + len(order))
    tex = ["\\begin{table}[!htbp]", "\\centering", "\\footnotesize", "\\setlength{\\tabcolsep}{4pt}",
           "\\begin{adjustbox}{max width=\\linewidth}", f"\\begin{{tabular}}{{@{{}}{cols}@{{}}}}", "\\toprule",
           f" & & \\multicolumn{{{len(order)}}}{{c}}{{Share of returned IDs (\\%)}} \\\\",
           f"\\cmidrule(l){{3-{2 + len(order)}}}",
           "\\textbf{Model} & Returned IDs & " + " & ".join(tex_escape(names[c]) for c in order) + " \\\\",
           "\\midrule"]
    for r in rows:
        tex.append(tex_escape(r["model"]) + f" & {r['n_occ']} & "
                   + " & ".join(pct(r["occ"][c], r["n_occ"]) for c in order) + " \\\\")
    tex += ["\\bottomrule", "\\end{tabular}", "\\end{adjustbox}",
            "\\caption{" + caption + "}",
            "\\label{tab:returned-ids-exist}", "\\end{table}"]
    with open(args.out + ".tex", "w", encoding="utf-8") as f:
        f.write("\n".join(tex) + "\n")
    print(f"\n-> {args.out}.md / .csv / .tex  ({len(rows)} runs)")


if __name__ == "__main__":
    main()
