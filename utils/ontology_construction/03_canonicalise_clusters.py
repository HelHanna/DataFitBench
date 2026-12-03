"""
Ontology construction, step 3 (canonicalisation): one standard name per task.

For every cluster of 02_cluster_task_descriptions.py, an LLM (GPT-5.2) receives all task
descriptions of the cluster and returns canonical task names together with the
descriptions they cover. It merges only descriptions of the same underlying ML objective
and keeps task variants with different requirements separate (prompt below; also in the
appendix of the thesis). The result is reviewed manually (step 4, manual refinement).

Input:  task_description_clusters.json
Output: canonical_tasks_per_cluster.json   {cluster_id: {"canonical_tasks": [{"canonical_name", "cluster_members"}]}}
"""
import json

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
client = OpenAI()

INPUT_CLUSTERS = "task_description_clusters.json"

with open(INPUT_CLUSTERS, encoding="utf8") as f:
    clusters = json.load(f)


def canonicalize_cluster(cluster_tasks):

    prompt = f"""
You are building a canonical machine learning task taxonomy.

You receive task descriptions extracted from scientific papers.
Your task is to normalize these descriptions into canonical ML task names.

The goal is NOT to create the smallest possible taxonomy.
The goal is to create a consistent taxonomy that preserves meaningful ML task distinctions.

A canonical task should represent a distinct machine learning capability that researchers would recognize as a task.

==================================================
CORE PRINCIPLE
==================================================

Merge descriptions ONLY when they refer to the same underlying ML objective.

Do NOT merge tasks only because they belong to the same broad task family.

The canonical task should be:

- specific enough to represent the actual ML capability
- general enough to remove irrelevant details
- comparable in granularity to common ML benchmark tasks


==================================================
WHEN TO MERGE
==================================================

Merge task descriptions when the differences are only:

- wording variations
- abbreviations
- singular/plural differences
- benchmark names
- dataset names
- evaluation names
- programming language
- implementation details


Examples:

"code generation"
"code synthesis"
"program synthesis"
"text-to-code generation"
"code generation (Codex-Eval)"
"function-level code generation"

-->
"Code generation"


"image captioning"
"image captioning (COCO)"
"image captioning (Flickr30k)"

-->
"Image captioning"



==================================================
WHEN NOT TO MERGE
==================================================

Keep tasks separate when they differ in:

- primary prediction objective
- input/output structure
- required reasoning capability
- type of generated output


Example:

"image captioning"
"visual question answering"

-->
"Image captioning"
"Visual question answering"



==================================================
PRESERVE MEANINGFUL SUBTASKS
==================================================

Do not collapse specific tasks into broad parent categories.

For example, these are related but should remain separate:

"mathematical question answering"
"multi-hop question answering"
"visual question answering"
"document question answering"
"open-domain question answering"

Do NOT map them all to:

"Question answering"


However, merge true variants of the same specific task:

"multi-hop question answering"
"multi-hop question answering over multiple documents"
"multi-paper question answering with citations"

-->
"Multi-hop question answering"



==================================================
TASK VS METHOD
==================================================

Only output tasks, not training methods, evaluation methods, or optimization approaches.

TASK:
A capability that the model learns.

METHOD:
How the model is trained or optimized.


Examples:


Keep:

"Reward modeling"
"Preference learning"
"Instruction following"


Do not output:

"RLHF"
"Instruction tuning"
"Supervised fine-tuning"



==================================================
CANONICAL NAME RULES
==================================================

Canonical names must:

- contain 1-4 words
- use terminology common in ML literature
- describe the capability itself
- be concise and stable

Do NOT include:

- datasets
- benchmarks
- model names
- architectures
- training procedures
- evaluation procedures
- explanations
- parentheses


GOOD:

"Dialogue generation"
"Instruction following"
"Preference learning"



BAD:

"Dialogue response generation for instruction-following assistants"
"Preference learning for reward modeling (chosen vs rejected)"
"Reward model evaluation via pairwise preference"





==================================================
INPUT CLUSTER
==================================================

{json.dumps(cluster_tasks, indent=2)}


==================================================
OUTPUT FORMAT
==================================================

Return JSON only.

Schema:

{{
    "canonical_tasks":
    [
        {{
            "canonical_name": "",
            "cluster_members":
            [
                ""
            ]
        }}
    ]
}}
"""

    response = client.responses.create(
        model="gpt-5.2",
        input=prompt,
    )

    return json.loads(response.output_text)


canonical_taxonomy = {}


OUTPUT_FILE = "canonical_tasks_per_cluster.json"


for cluster in clusters:

    cid = cluster["cluster_id"]
    tasks = cluster["tasks"]

    print(f"Cluster {cid} ({len(tasks)} tasks)")


    result = canonicalize_cluster(tasks)


    canonical_taxonomy[cid] = result


    # save after every cluster, so an interrupted run loses nothing
    with open(
        OUTPUT_FILE,
        "w",
        encoding="utf8"
    ) as f:

        json.dump(
            canonical_taxonomy,
            f,
            indent=2,
            ensure_ascii=False
        )


    print(f"Saved cluster {cid}")



print("Finished.")
