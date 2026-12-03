"""
Ontology construction, step 4 (manual refinement): find remaining near-duplicates.

After each round of manual refinement, the canonical task names are embedded with
all-mpnet-base-v2 and clustered with a fixed cosine-distance threshold (0.25). Clusters
with more than one name are candidates for duplicates that are then checked by hand.

Input:  canonical_task_list_refined.json   (list of canonical task names)
Output: duplicate_candidates.json
"""
import json
from collections import defaultdict
from statistics import mean, median

from sentence_transformers import SentenceTransformer
from sklearn.cluster import AgglomerativeClustering


# canonical task list after a round of manual refinement
# (first round: canonical_task_list.json from 03b_collect_canonical_names.py)
INPUT_JSON = "canonical_task_list_refined.json"
OUTPUT_JSON = "duplicate_candidates.json"


# ==========================================================
# Load model
# ==========================================================

print("Loading model")

model = SentenceTransformer(
    "sentence-transformers/all-mpnet-base-v2"
)

print("model loaded")



# ==========================================================
# Load canonical tasks
# ==========================================================

with open(INPUT_JSON, encoding="utf8") as f:
    canonical_tasks = json.load(f)


tasks = sorted(
    set(canonical_tasks)
)


print(f"Canonical tasks: {len(tasks)}")



# ==========================================================
# Embeddings
# ==========================================================

embeddings = model.encode(
    tasks,
    normalize_embeddings=True
)



# ==========================================================
# Clustering
# ==========================================================

clusterer = AgglomerativeClustering(
    metric="cosine",
    linkage="average",
    distance_threshold=0.25,
    n_clusters=None   # number of clusters follows from the distance threshold
)


labels = clusterer.fit_predict(embeddings)



clusters = defaultdict(list)


for task, label in zip(tasks, labels):
    clusters[label].append(task)



# ==========================================================
# Statistics
# ==========================================================

cluster_sizes = [
    len(v)
    for v in clusters.values()
]


print("\n" + "=" * 70)
print("CANONICAL TASK CLUSTER STATISTICS")
print("=" * 70)

print(f"Tasks:                      {len(tasks)}")
print(f"Clusters:                   {len(clusters)}")
print(f"Mean cluster size:          {mean(cluster_sizes):.2f}")
print(f"Median cluster size:        {median(cluster_sizes)}")
print(f"Largest cluster:            {max(cluster_sizes)}")

print("=" * 70)



# ==========================================================
# Save clusters
# ==========================================================

output = []

for cid in sorted(clusters):

    output.append(
        {
            "cluster_id": int(cid),
            "size": len(clusters[cid]),
            "canonical_tasks": sorted(clusters[cid])
        }
    )


with open(
    OUTPUT_JSON,
    "w",
    encoding="utf8"
) as f:

    json.dump(
        output,
        f,
        indent=2,
        ensure_ascii=False
    )


print("\nSaved canonical clusters.")
