"""
Benchmark construction, step 06: group the annotated datasets of each paper by usage.

Deterministic, no LLM: for every paper, all datasets with the same usage form one
usage group, and their tasks, capabilities, learning objectives, modalities and domains
are pooled. Each (paper, usage) group becomes one research need of the benchmark.

Input:  paper_dataset_annotations.json (output of step 05)
Output: usage_groups.jsonl
"""
import argparse
import json
import os
from collections import defaultdict


def normalize_to_list(value):
    """Handles fields that the LLM of step 05 sometimes returns as a single
    string and sometimes as a list (e.g. modality/domain are documented
    as lists in the prompt schema but often come back as a plain string).
    Always returns a flat list of non-empty strings."""
    if value is None:
        return []
    if isinstance(value, list):
        return [v for v in value if v]
    return [value]


def build_usage_groups(paper_data: dict) -> dict:
    """Pure Python: group datasets by usage, aggregate task/capability/
    learning-objective/modality/domain annotations. No LLM involved --
    this is a deterministic groupby + dedup operation."""

    usage_groups = defaultdict(lambda: {
        "datasets": set(),
        "canonical_tasks": set(),
        "specific_tasks": set(),
        "capabilities": set(),
        "learning_objectives": set(),
        "modality": set(),
        "domain": set(),
    })

    for dataset in paper_data.get("datasets", []):
        names = normalize_to_list(dataset.get("name"))
        if not names:
            continue

        # --- tasks: canonical_tasks + specific_tasks are both provided
        #     directly by step 05, no separate mapped/unmapped split ---
        canonical_tasks = set()
        specific_tasks = set()
        for tm in dataset.get("task_mentions", []):
            canonical_tasks.update(normalize_to_list(tm.get("canonical_tasks")))
            specific_tasks.update(normalize_to_list(tm.get("specific_tasks")))

        # --- capabilities ---
        capabilities = set()
        for cm in dataset.get("capability_mentions", []):
            capabilities.update(normalize_to_list(cm.get("capabilities")))

        # --- learning objectives ---
        learning_objectives = set()
        for lm in dataset.get("learning_objective_mentions", []):
            learning_objectives.update(normalize_to_list(lm.get("learning_objectives")))

        # --- modality (defensively normalized: seen as both a string
        #     and a list in practice) ---
        modalities = set()
        for mm in dataset.get("modality_mentions", []):
            modalities.update(normalize_to_list(mm.get("modality")))

        # --- domain (same defensive handling) ---
        domains = set()
        for dm in dataset.get("domain_mentions", []):
            domains.update(normalize_to_list(dm.get("domain")))

        # --- usages this dataset was mentioned under ---
        usages = {
            um["usage"] for um in dataset.get("usage_mentions", [])
            if um.get("usage")
        }

        for usage in usages:
            g = usage_groups[usage]
            g["datasets"].update(names)
            g["canonical_tasks"].update(canonical_tasks)
            g["specific_tasks"].update(specific_tasks)
            g["capabilities"].update(capabilities)
            g["learning_objectives"].update(learning_objectives)
            g["modality"].update(modalities)
            g["domain"].update(domains)

    return {
        usage: {
            "datasets": sorted(g["datasets"]),
            "canonical_tasks": sorted(g["canonical_tasks"]),
            "specific_tasks": sorted(g["specific_tasks"]),
            "capabilities": sorted(g["capabilities"]),
            "learning_objectives": sorted(g["learning_objectives"]),
            "modality": sorted(g["modality"]),
            "domain": sorted(g["domain"]),
        }
        for usage, g in usage_groups.items()
    }


def load_json(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(data: dict, path: str) -> None:
    tmp_path = path + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    os.replace(tmp_path, path)


def save_jsonl(data: dict, path: str) -> None:
    """Writes one JSON object per line, one line per paper.
    `data` is the {paper_id: record} dict; each record already
    contains its own "id" field, so no information is lost by
    dropping the outer dict structure."""
    tmp_path = path + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        for paper_id, record in data.items():
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    os.replace(tmp_path, path)


def main():
    parser = argparse.ArgumentParser(
        description="Groups dataset annotations per paper by usage (no LLM)."
    )
    parser.add_argument("--input", "-i", default="paper_dataset_annotations.json")
    parser.add_argument("--output", "-o", default="usage_groups.jsonl")
    parser.add_argument(
        "--format", "-f", choices=["json", "jsonl"], default="jsonl",
        help="Output format (default: jsonl)"
    )
    args = parser.parse_args()

    data = load_json(args.input)
    results = {}

    for paper_id, paper_data in data.items():
        results[paper_id] = {
            "id": paper_data.get("id", paper_id),
            "title": paper_data.get("title", ""),
            "usage_groups": build_usage_groups(paper_data),
        }

    if args.format == "jsonl":
        save_jsonl(results, args.output)
    else:
        save_json(results, args.output)

    print(f"Done. {len(results)} papers processed. Output: {args.output} ({args.format})")


if __name__ == "__main__":
    main()
