"""Utility (manual validation): extract the LLM requirement profiles of selected papers
(output of benchmark_construction/07_map_requirements_to_ontology.py) into the JSON format
of the manual paper annotations, so they can be checked by hand.

Usage:
  python utils/extract_llm_profiles_for_manual_check.py requirement_profiles.jsonl --out profiles_for_manual_check.json
  python utils/extract_llm_profiles_for_manual_check.py requirement_profiles.jsonl --ids 2401.14019 2402.14086 --out ...
  (default ids: the eight papers without a manual annotation from the evaluation warnings)

Conversion:
  task          = canonical_tasks of the usage group (plus any task that has task-specific
                  facet values in llm_gold_labels, which the mapping step can add)
  facets        = llm_gold_labels.task_specific_facet_values, merged over the tasks
  global_facets = llm_gold_labels.general_facet_values
  ontology paths "a.b" and "a:b" are written as "a > b", as in the manual files
"""
import argparse, json, re
from pathlib import Path

DEFAULT_IDS = ["2401.14019", "2402.14086", "2403.03507", "2403.11901",
               "2404.05961", "2404.07979", "2404.16710", "2405.14906"]


def path(v):
    return " > ".join(p.strip() for p in re.split(r"[.:]", str(v)) if p.strip())


def uniq(xs):
    out = []
    for x in xs:
        if x not in out:
            out.append(x)
    return out


def convert_group(g):
    gold = g.get("llm_gold_labels") or {}
    ts = gold.get("task_specific_facet_values") or {}
    gen = gold.get("general_facet_values") or {}
    tasks = uniq(list(g.get("canonical_tasks") or []) + [t for t, f in ts.items() if any(f.values())])
    facets = {}
    for t, fs in ts.items():
        for name, vals in (fs or {}).items():
            vals = [path(v) for v in (vals or []) if str(v).strip()]
            if vals:
                facets[name] = uniq(facets.get(name, []) + vals)
    gfac = {}
    for name, vals in gen.items():
        vals = uniq(path(v) for v in (vals or []) if str(v).strip())
        if vals:
            gfac[name] = vals
    return {"datasets": list(g.get("datasets") or []), "task": tasks, "facets": facets, "global_facets": gfac}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step4")
    ap.add_argument("--ids", nargs="+", default=DEFAULT_IDS)
    ap.add_argument("--out", default="profiles_for_manual_check.json")
    a = ap.parse_args()
    want = [str(i) for i in a.ids]
    found = {}
    with open(a.step4, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            pid = str(r.get("id"))
            if pid in want:
                found[pid] = {"id": pid, "title": " ".join(str(r.get("title", "")).split()),
                              "usage_groups": {u: convert_group(g) for u, g in (r.get("usage_groups") or {}).items()}}
    out = [found[i] for i in want if i in found]
    Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    missing = [i for i in want if i not in found]
    print(f"wrote {len(out)} papers to {a.out}" + (f"; not found: {', '.join(missing)}" if missing else ""))
    for p in out:
        print(f"  {p['id']}: " + ", ".join(f"{u} ({len(g['task'])} tasks)" for u, g in p["usage_groups"].items()))


if __name__ == "__main__":
    main()
