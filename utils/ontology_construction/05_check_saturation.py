"""
Ontology construction, step 5 (saturation): map the tasks of additional papers to the
existing task inventory.

The task descriptions extracted from additional papers (same extraction as step 1) are
embedded with all-mpnet-base-v2 and compared with the canonical tasks of the inventory.
For every description, the three most similar canonical tasks are listed. Descriptions
whose best match reaches a cosine similarity of 0.80 count as covered; all others are
written to a review file. All mappings were then checked manually; tasks that fit no
existing class were added to the inventory.

Input:  canonical_task_list_refined.json (task inventory),
        task_descriptions_additional_papers.json (additional papers)
Output: saturation_covered.json, saturation_needs_review.json
"""
import json
from collections import defaultdict

import numpy as np
from sentence_transformers import SentenceTransformer


# ==========================================================
# Files
# ==========================================================

ONTOLOGY_FILE = "canonical_task_list_refined.json"          # task inventory after the manual refinement
VALIDATION_FILE = "task_descriptions_additional_papers.json"   # tasks of the additional papers
COVERED_FILE = "saturation_covered.json"
REVIEW_FILE = "saturation_needs_review.json"


# ==========================================================
# Load model
# ==========================================================

print("Loading model...")

model = SentenceTransformer(
    "sentence-transformers/all-mpnet-base-v2"
)

print("Model loaded.")


# ==========================================================
# Load ontology
# ==========================================================

with open(ONTOLOGY_FILE, encoding="utf8") as f:
    canonical_tasks = json.load(f)


print(f"Canonical tasks: {len(canonical_tasks)}")


# ==========================================================
# Embed ontology
# ==========================================================

canonical_embeddings = model.encode(
    canonical_tasks,
    normalize_embeddings=True
)


# ==========================================================
# Extract validation tasks
# ==========================================================

validation_tasks = set()

with open(VALIDATION_FILE, encoding="utf8") as f:
    papers = json.load(f)

for paper in papers.values():

    for dataset in paper["datasets"]:

        for mention in dataset["task_mentions"]:

            for task in mention["specific_tasks"]:
                validation_tasks.add(task)


validation_tasks = sorted(validation_tasks)

print(f"Validation tasks: {len(validation_tasks)}")


# ==========================================================
# Embed validation tasks
# ==========================================================

validation_embeddings = model.encode(
    validation_tasks,
    normalize_embeddings=True
)


# ==========================================================
# Find Top-3 nearest ontology tasks
# ==========================================================

SIMILARITY_THRESHOLD = 0.80

covered = []
needs_review = []

for task, emb in zip(validation_tasks, validation_embeddings):

    # Cosine similarities
    similarities = np.dot(canonical_embeddings, emb)

    # indices of the three most similar canonical tasks
    top_indices = np.argsort(similarities)[::-1][:3]

    top_matches = []

    for rank, idx in enumerate(top_indices, start=1):
        top_matches.append({
            "rank": rank,
            "canonical_task": canonical_tasks[idx],
            "similarity": round(float(similarities[idx]), 4)
        })

    result = {
        "validation_task": task,
        "top_matches": top_matches
    }

    # decision based on the best match
    if top_matches[0]["similarity"] >= SIMILARITY_THRESHOLD:
        covered.append(result)
    else:
        needs_review.append(result)

# ==========================================================
# Statistics
# ==========================================================

total = len(validation_tasks)

print("\n" + "=" * 60)
print("ONTOLOGY COVERAGE")
print("=" * 60)

print(f"Validation tasks : {total}")
print(f"Covered          : {len(covered)}")
print(f"Need review      : {len(needs_review)}")
print(f"Coverage         : {len(covered)/total:.1%}")

print("=" * 60)


# ==========================================================
# Save
# ==========================================================

with open(
    COVERED_FILE,
    "w",
    encoding="utf8"
) as f:

    json.dump(
        covered,
        f,
        indent=2,
        ensure_ascii=False
    )


with open(
    REVIEW_FILE,
    "w",
    encoding="utf8"
) as f:

    json.dump(
        needs_review,
        f,
        indent=2,
        ensure_ascii=False
    )

print("\nSaved:")
print(f" - {COVERED_FILE}")
print(f" - {REVIEW_FILE}")
