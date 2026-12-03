"""
Ontology construction, step 3 (canonicalisation): collect the canonical task names.

Flattens the output of 03_canonicalise_clusters.py into one sorted list of unique
canonical task names, which is the starting point of the manual refinement (step 4).

Input:  canonical_tasks_per_cluster.json
Output: canonical_task_list.json
"""
import json

INPUT_FILE = "canonical_tasks_per_cluster.json"

with open(INPUT_FILE, encoding="utf8") as f:
    canonical_data = json.load(f)


canonical_names = []

for cluster in canonical_data.values():

    for task in cluster["canonical_tasks"]:

        canonical_names.append(
            task["canonical_name"]
        )


# remove duplicates and sort
canonical_names = sorted(set(canonical_names))


print(f"Canonical tasks: {len(canonical_names)}")

with open(
    "canonical_task_list.json",
    "w",
    encoding="utf8"
) as f:

    json.dump(
        canonical_names,
        f,
        indent=2,
        ensure_ascii=False
    )
