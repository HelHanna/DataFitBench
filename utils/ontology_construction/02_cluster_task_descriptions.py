"""
Ontology construction, step 2 (clustering): group similar task descriptions.

Collects the unique specific task descriptions that an LLM extracted for the datasets of
the 100 papers (step 1, extraction) and embeds them with all-mpnet-base-v2. Agglomerative
clustering (cosine distance, average linkage) groups them into 120 clusters. The clusters
are only candidates for merging; the LLM of 03_canonicalise_clusters.py proposes the
canonical names.

Input:  task_descriptions.json   (task descriptions per paper and dataset)
Output: task_description_clusters.json         (input of 03_canonicalise_clusters.py)
"""

import json
from collections import defaultdict, Counter
from statistics import mean, median

from sentence_transformers import SentenceTransformer
from sklearn.cluster import AgglomerativeClustering


INPUT_JSON = "task_descriptions.json"   # step 1: task descriptions of the 100 papers


# ==========================================================
# Load model
# ==========================================================

print("Loading model")

model = SentenceTransformer(
    "sentence-transformers/all-mpnet-base-v2"
)

print("model loaded")


# ==========================================================
# Extract unique specific tasks
# ==========================================================

tasks = set()


with open(INPUT_JSON, encoding="utf8") as f:
    papers = json.load(f)


for paper in papers.values():

    for ds in paper["datasets"]:

        for mention in ds["task_mentions"]:

            for task in mention["specific_tasks"]:
                tasks.add(task)



# sorted for a reproducible order
specific_tasks = sorted(tasks)


print(f"Unique specific tasks: {len(specific_tasks)}")



# ==========================================================
# Embeddings
# ==========================================================

# only the specific task is embedded (not the high-level task)

embeddings = model.encode(
    specific_tasks,
    normalize_embeddings=True
)



# ==========================================================
# Clustering
# ==========================================================

clusterer = AgglomerativeClustering(
    metric="cosine",
    linkage="average",
    n_clusters=120
)


labels = clusterer.fit_predict(embeddings)



clusters = defaultdict(list)


for task, label in zip(specific_tasks, labels):
    clusters[label].append(task)



# ==========================================================
# Statistics
# ==========================================================

cluster_sizes = [
    len(tasks)
    for tasks in clusters.values()
]


n_clusters = len(cluster_sizes)
n_tasks = len(specific_tasks)


singletons = sum(
    1 for s in cluster_sizes if s == 1
)

pairs = sum(
    1 for s in cluster_sizes if s == 2
)

large = sum(
    1 for s in cluster_sizes if s >= 5
)



print("\n" + "=" * 70)
print("CLUSTER STATISTICS")
print("=" * 70)

print(f"Tasks:                      {n_tasks}")
print(f"Clusters:                   {n_clusters}")
print(f"Mean cluster size:          {mean(cluster_sizes):.2f}")
print(f"Median cluster size:        {median(cluster_sizes)}")
print(f"Largest cluster:            {max(cluster_sizes)}")
print(f"Smallest cluster:           {min(cluster_sizes)}")

print()

print(f"Singletons (1 task):        {singletons}")
print(f"Clusters of 2:              {pairs}")
print(f"Clusters of >= 5:           {large}")

print("=" * 70)



# ==========================================================
# Save clusters for LLM
# ==========================================================

cluster_output = []


for cid in sorted(clusters):

    cluster_output.append(
        {
            "cluster_id": int(cid),
            "size": len(clusters[cid]),
            "tasks": sorted(clusters[cid])
        }
    )



OUTPUT_JSON = "task_description_clusters.json"


with open(
    OUTPUT_JSON,
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        cluster_output,
        f,
        indent=2,
        ensure_ascii=False
    )


print(f"\nSaved clusters to {OUTPUT_JSON}")
