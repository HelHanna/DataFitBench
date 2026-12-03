"""
Benchmark construction, step 05: annotate each extracted dataset.

For the datasets found by 04_extract_datasets_and_usage.py, an LLM (GPT-5.2) annotates
the task (canonical task and specific task), capabilities, learning objective,
modality and domain, each with evidence quoted from the paper. The input text is built
in the same way as in step 04 (title + abstract + extracted sections). The usage
information from step 04 is merged with the new annotations.

A deterministic check flags datasets for manual review whose canonical task is
"regression" although the evidence only describes intrinsic language-modelling metrics
(perplexity, bits per byte, ...).

Input:  papers_to_annotate.jsonl, paper_sections.json,
        paper_datasets_and_usages.json (output of step 04)
Output: paper_dataset_annotations.json
        paper_dataset_annotations_flagged.jsonl (flags for manual review)
"""
import re
import os
import json
from dotenv import load_dotenv

load_dotenv()

from openai import OpenAI
client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))

MODEL = "gpt-5.2"

INPUT_PAPERS_FILE = "papers_to_annotate.jsonl"   # papers to annotate (id or paper_id, title, abstract)
SECTIONS_TEXT_FILE = "paper_sections.json"
DATASETS_AND_USAGES_FILE = "paper_datasets_and_usages.json"
DATASET_ANNOTATIONS_FILE = "paper_dataset_annotations.json"
FLAGGED_ANNOTATIONS_FILE = "paper_dataset_annotations_flagged.jsonl"


# ============================================================
# PROGRESS PERSISTENCE
# ============================================================

def load_progress(filename: str) -> dict:
    if os.path.exists(filename):
        with open(filename, "r", encoding="utf-8") as f:
            content = f.read().strip()

            if not content:
                print(f"WARNING: {filename} is empty, starting fresh")
                return {}

            try:
                return json.loads(content)
            except json.JSONDecodeError:
                print(f"WARNING: {filename} is corrupted, starting fresh")
                return {}

    return {}


def save_progress(results: dict, filename: str):
    with open(filename, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)


def load_json(filename: str) -> dict:
    if os.path.exists(filename):
        with open(filename, "r", encoding="utf-8") as f:
            content = f.read().strip()
            if not content:
                return {}
            try:
                return json.loads(content)
            except json.JSONDecodeError:
                print(f"WARNING: {filename} is corrupted or empty")
                return {}
    return {}


def append_flag(entry: dict, filename: str):
    with open(filename, "a", encoding="utf-8") as f:
        json.dump(entry, f, ensure_ascii=False)
        f.write("\n")


# ============================================================
# INPUT TEXT ASSEMBLY (same as in 04_extract_datasets_and_usage.py)
# ============================================================

def build_paper_text(title: str, abstract: str, sections: dict) -> str:
    """
    Combines title, abstract, and pre-extracted section texts into a
    single input string for the LLM. `sections` is a dict of
    {section_path: section_text} as saved by the ar5iv extraction
    script. Section paths are included as headers so the LLM retains
    some structural context.
    """
    parts = []

    if title:
        parts.append(f"Title: {title}")
    if abstract:
        parts.append(f"Abstract: {abstract}")

    for path, text in sections.items():
        if text and text.strip():
            parts.append(f"[{path}]\n{text.strip()}")

    return "\n\n".join(parts)


# ============================================================
# JSON PARSING HELPER
# ============================================================

def _parse_llm_json(raw_text: str, label: str):
    raw_text = raw_text.strip()
    raw_text = re.sub(r"```(?:json)?\s*", "", raw_text).strip()

    try:
        return json.loads(raw_text)
    except json.JSONDecodeError as e:
        print(f"    [{label}] JSON parse error at pos {e.pos}: {repr(raw_text[max(0, e.pos - 20):e.pos + 20])}")
        try:
            last_brace = raw_text.rfind('}')
            if last_brace == -1:
                return []
            partial = raw_text[:last_brace + 1]
            salvaged = json.loads(partial + ']')
            print(f"    [{label}] Salvaged {len(salvaged)} entries from partial output")
            return salvaged
        except Exception as e2:
            print(f"    [{label}] Salvage also failed: {e2}")
            return []


def _name_key(name):
    """Normalize the 'name' field (string or list) into a hashable merge key."""
    if isinstance(name, list):
        return tuple(name)
    return (name,)


# ============================================================
# DETERMINISTIC SAFETY NET: LM-EVAL-METRIC-AS-REGRESSION DETECTOR
# ============================================================

# Phrases characteristic of intrinsic language-modeling evaluation
# metrics that the LLM has been observed to mistake for a "regression"
# canonical task (e.g. Paloma being classified as regression because
# perplexity/bits-per-byte are continuous numbers). This is NOT an
# exhaustive linguistic classifier -- it's a cheap, deterministic
# tripwire that catches the specific, observed failure pattern so it
# is at minimum flagged for review rather than silently accepted.
_LM_METRIC_PHRASES = [
    "perplexity",
    "bits-per-byte",
    "bits per byte",
    "bpb",
    "log-likelihood",
    "log likelihood",
    "cross-entropy loss",
    "held-out text",
    "intrinsic language modeling evaluation",
    "intrinsic language-modeling evaluation",
]


def flag_lm_metric_regression(dataset_entry: dict) -> list:
    """
    Scans a single dataset's task_mentions for a "regression" canonical
    task whose specific_tasks/evidence look like intrinsic
    language-modeling evaluation (perplexity, bits-per-byte, etc.)
    rather than a genuine regression task. Returns a list of flag dicts
    (empty if nothing suspicious found). Does NOT remove or alter the
    annotation -- flags are informational, for manual review, since a
    keyword match alone isn't reliable enough to auto-correct on.
    """
    flags = []

    for tm in dataset_entry.get("task_mentions", []):
        canonical_tasks = tm.get("canonical_tasks", []) or []
        if "regression" not in canonical_tasks:
            continue

        text_to_check = " ".join(
            (tm.get("specific_tasks", []) or []) + (tm.get("evidence", []) or [])
        ).lower()

        matched_phrases = [p for p in _LM_METRIC_PHRASES if p in text_to_check]
        if matched_phrases:
            flags.append({
                "dataset": dataset_entry.get("name"),
                "issue": "canonical task 'regression' co-occurs with language-modeling evaluation metric language",
                "matched_phrases": matched_phrases,
                "specific_tasks": tm.get("specific_tasks", []),
                "evidence": tm.get("evidence", []),
            })

    return flags


# ============================================================
# PASS 2: DATASET ANNOTATION
# ============================================================

ANNOTATION_PROMPT_TEMPLATE = """You are a scientific paper evidence extraction assistant.

Your task is to annotate datasets that have already been identified in a
scientific paper.

For each provided dataset, extract evidence-supported information about:

1. machine learning task
2. canonical task hypothesis
3. global capabilities / properties
4. learning objective
5. modality
6. domain

The distinction between these concepts is critical.


==================================================
INPUT
==================================================

Paper excerpt:
{paper_text}

Datasets already identified in this paper:
{dataset_list_json}


==================================================
CORE PRINCIPLE
==================================================

TASK describes WHAT the dataset directly asks a model to do.

CAPABILITY describes WHAT ability is tested or required.

LEARNING OBJECTIVE describes HOW a model is trained to learn a
representation, prediction objective, or reward function.

MODALITY describes WHAT FORM the data takes.

DOMAIN describes WHAT the data is about.

USAGE describes HOW the authors use the dataset and is already provided
from Pass 1.

Do not confuse these levels.

In particular:

- pretraining, fine-tuning, training, evaluation and ablation are USAGE.
- language modeling, masked language modeling, contrastive learning and
  embedding learning are LEARNING OBJECTIVES.
- reasoning, instruction following, factual knowledge, multilingual ability
  and long-context understanding are CAPABILITIES / GLOBAL FACETS.
- question answering, classification, retrieval, generation, parsing, etc.
  are TASKS.
- perplexity, bits-per-byte, log-likelihood, and cross-entropy loss are
  EVALUATION METRICS, not tasks. A dataset scored using one of these
  metrics is being used for intrinsic language-modeling evaluation, and
  should generally receive NO canonical task at all (return an empty
  list), unless the dataset ALSO has a genuine separate task structure
  independent of that metric (e.g. it also has labeled classification
  items).


==================================================
CANONICAL TASK HYPOTHESIS
==================================================

Choose zero, one, or more canonical tasks from the following list.

Use the definitions strictly.

1. question_answering:
Semantic goal: Determine an answer to an explicit or implicit question based on an input, context, or knowledge source.
Input: A question, optionally accompanied by context, candidate answers, or an external knowledge source.
Output: An answer that resolves the question.
Defining relation: question → answer.
Examples:
“What is the capital of France?” → “Paris”
“Is water composed of hydrogen and oxygen?” → “Yes”
“What is the capital of France? A) Berlin B) Paris C) Rome” → “B) Paris”
Passage + “Who wrote the paper?” → “John Smith”
“Name three planets.” → “Mercury, Venus, Earth”
Not this task when: The output is a predefined semantic category assigned to an input rather than an answer to a question; an existing document/item is retrieved; or new content is produced without answering a question.


2. classification:
Semantic goal: Assign an input to one or more predefined semantic categories.
Input: An instance with properties or content to be categorized.
Output: One or more predefined semantic labels.
Defining relation: instance → category.
Examples:
“I love this movie.” → positive
Image of a cat → cat
Email → spam
Not this task when: The output is an answer to a question, an existing retrieved item, a newly generated artifact, or a group discovered without predefined categories.


3. retrieval:
Semantic goal: Find existing information or items relevant to an information need from a collection.
Input: A query or information need and a collection of candidate items.
Output: One or more existing items or pieces of information from the collection.
Defining relation: information need → existing item(s).
Examples:
“papers about multilingual translation” → relevant papers
Query → relevant passage from a document
Not this task when: The system creates new content, assigns a predefined label, extracts structured information from a retrieved item, or merely orders already identified candidates.


4. ranking_and_recommendation:
Semantic goal: Determine the relative relevance, similarity, preference, or suitability of existing candidate items.
Input: A query, user/context, and a set of candidate items.
Output: An ordered list or preference over the candidate items.
Defining relation: query/user/context + candidates → ordered/preferred candidates.
Examples:
Query + 100 documents → documents ordered by relevance
User profile + candidate movies → movies ranked by preference
Image + candidate images → images ordered by similarity
Not this task when: The system must first find items from an unrestricted collection without ranking being the central objective, or when it generates a new item rather than selecting/ordering existing candidates.


5. generation:
Semantic goal: Produce new content or a transformed version of existing content based on an input, instruction, or conditioning signal.
Input: An input, instruction, context, or conditioning signal.
Output: Newly produced or intentionally transformed content.
Defining relation: input/condition → new or transformed content.
Examples:
“Write a story about a robot.” → a new story
English sentence → German translation
Article → summary
Image → caption
Incorrect sentence → corrected sentence
Problem → proof
Code → unit test
Not this task when: The output is a predefined label, an existing item retrieved from a collection, a direct symbolic transcription of the input, or structured information extracted from the input.


6. transcription:
Semantic goal: Convert perceptual or sequential input into its corresponding textual or symbolic representation.
Input: Speech, handwriting, visual text, music, or another signal containing an existing symbolic representation.
Output: A textual or symbolic representation corresponding to the input.
Defining relation: perceptual/sequential signal → corresponding representation.
Examples:
Speech recording → “Hello, how are you?”
Image containing “STOP” → STOP
Handwritten sentence → digital text
Music recording → musical notation/MIDI representation
Photograph or scanned document containing printed text → digital text (OCR)
Not this task when: The output describes or interprets the input semantically rather than representing information directly encoded in it. For example, image → “A dog is running” is caption generation, not transcription.


7. information_extraction
Semantic goal: Identify and extract specific structured information, entities, relations, events, or semantic elements contained in an input.
Input: Unstructured or semi-structured content.
Output: Explicitly identified structured information from that content.
Defining relation: input → contained structured information.
Examples:
“Marie Curie was born in Warsaw.” → Marie Curie = PERSON, Warsaw = LOCATION
“John works for Google.” → (John, works_for, Google)
“Mary entered the room. She sat down.” → Mary = She
Sentence → John = agent, door = patient
Not this task when: The system assigns the entire input to a predefined category, retrieves an existing item, or constructs a complete structural representation of the input.


8. detection_and_localization:
Semantic goal: Determine whether a target object, event, anomaly, defect, or other phenomenon is present and, where applicable, determine where it occurs.
Input: An observation such as an image, video, document, or sensor signal.
Output: Detected target(s), optionally together with their location.
Defining relation: observation → target presence/location.
Examples:
Image → car + bounding box
Factory image → defect detected + defect location
Satellite image pair → changed region
Document image → locations of tables and figures
Sensor signal → detected anomaly
Not this task when: The goal is to assign a category to the entire input, partition the input into pixel/region labels, or maintain an object's identity across multiple observations.


9. regression:
Semantic goal: Predict a quantitative or continuously valued target from an input.
Input: An instance with properties relevant to a numerical target.
Output: A numerical value, vector, probability, count, or other quantitative estimate.
Defining relation: input → quantitative value.
Examples:
House features → predicted price = €420,000
Image → estimated age = 34.5 years
Image → depth = 4.2 m
Sentence pair → similarity = 0.82
Not this task when: The output is a predefined categorical label, or the defining characteristic is specifically that the prediction concerns a future state or value.


10. segmentation:
Semantic goal: Partition an input into meaningful regions, elements, or instances by assigning labels or boundaries to its parts.
Input: An image or other structured spatial input.
Output: A partition of the input into labeled regions or instances.
Defining relation: input → labeled partition.
Examples:
Image → every pixel labeled road, car, person (semantic segmentation)
Image → separate masks for three individual dogs (instance segmentation)
Image → semantic classes + individual instance IDs (panoptic segmentation)
Not this task when: The system only identifies/locates an object with a bounding box, rather than assigning the input's parts to regions.


11. forecasting:
Semantic goal: Predict future states, values, events, motions, or trajectories from observations available before the prediction point.
Input: Historical or currently observed information ordered in time.
Output: A prediction concerning a future state, value, event, or trajectory.
Defining relation: past/current observations → future outcome.
Examples:
Previous week's temperatures → tomorrow's temperature
Past sales → next month's sales
Observed vehicle trajectory → future trajectory
Previous events → predicted next event
Not this task when: The target is not explicitly future-oriented. A numerical prediction about the current input is regression rather than forecasting.


12. clustering:
Semantic goal: Group instances into meaningful groups according to their similarity without relying on predefined semantic class labels.
Input: A collection of instances.
Output: Discovered groups or cluster assignments.
Defining relation: instances → discovered groups.
Examples:
10,000 documents → clusters of thematically similar documents
Customer records → discovered customer groups
Embeddings → groups of similar instances
Not this task when: The categories are predefined before prediction, in which case the task is classification.


13. parsing:
Semantic goal: Convert an input into an explicit structured representation of its syntactic, semantic, discourse, or compositional structure.
Input: A linguistic, visual, or other structured input.
Output: A formal structural representation such as a tree, graph, or logical form.
Defining relation: input → structural representation.
Examples:
“The dog chased the cat.” → dependency tree
Sentence → constituency tree
Sentence → AMR graph
Image → structured scene representation
Not this task when: The system extracts only selected entities, relations, or other pieces of information rather than representing the overall structure.


14. tracking:
Semantic goal: Maintain the identity or state of a target across multiple observations, time steps, or interaction turns.
Input: A sequence of observations containing one or more evolving targets.
Output: Temporally linked states, locations, or identities of the targets.
Defining relation: sequence of observations → continuous target identity/state.
Examples:
Video → car #7 tracked across frames
Video → human pose tracked across frames
Dialogue → current dialogue state maintained across turns
Music → beat positions tracked over time
Not this task when: Objects are independently detected without maintaining identity across observations, or future states are predicted rather than observed states tracked.


15. reconstruction_and_completion:
Semantic goal: Recover or infer missing, incomplete, or unobserved parts of an object, scene, shape, or other representation.
Input: A partial, incomplete, masked, or otherwise insufficient observation.
Output: A more complete representation containing inferred missing information.
Defining relation: partial observation → reconstructed/complete representation.
Examples:
Partial 3D scan → complete object
Multiple camera views → reconstructed 3D scene
Partial point cloud → complete shape
Masked image → missing region filled (inpainting)
Image → content extended beyond its original boundaries (outpainting)
Partial scene → inferred unseen semantic regions (semantic scene completion)
Not this task when: The input is complete but degraded and the goal is only to improve its quality; that is restoration/enhancement.


16. alignment_and_matching:
Semantic goal: Determine correspondences, equivalences, or structural/semantic alignment between two or more inputs or representations.
Input: Two or more representations to be compared or aligned.
Output: Correspondences, matches, or an alignment between them.
Defining relation: input A + input B → correspondence/alignment.
Examples:
Two 3D scans → spatially aligned scans (registration)
Two graphs → corresponding nodes/edges (graph matching)
“IBM” + “International Business Machines” → same entity (entity matching)
Two DNA sequences → aligned sequence positions
Not this task when: The system assigns a predefined class to an individual input or retrieves an item from a collection.


17. restoration_and_enhancement:
Semantic goal: Recover or improve the quality, clarity, or appearance of an existing input while preserving its underlying content.
Input: An existing but degraded or low-quality representation.
Output: An improved representation of substantially the same content.
Defining relation: degraded input → improved representation.
Examples:
Noisy image → denoised image
Blurry image → deblurred image
Hazy photograph → dehazed photograph
Low-resolution image → super-resolved image
Dark image → relit image
Grayscale image → colorized image
Not this task when: Missing content must be inferred as part of reconstructing an incomplete observation, or the system creates content beyond the original information.


18. source_separation:
Semantic goal: Separate a mixed observation into its underlying constituent sources or components.
Input: A mixture containing multiple underlying sources.
Output: The individual separated sources.
Defining relation: mixture → constituent sources.
Examples:
Recording of two speakers → speaker A + speaker B
Speech + music recording → speech track + music track
Mixed audio → isolated target speaker (target-source extraction)
Not this task when: The goal is merely to detect that a source is present or classify the mixture without recovering the individual constituent sources.


19. control_and_navigation:
Semantic goal: Select or execute actions that control an agent or system to achieve a desired state, behavior, or destination.
Input: Current state/observation, potentially together with a goal.
Output: Actions, control commands, or an action sequence.
Defining relation: state/observation + goal → action.
Examples:
Robot state + target location → movement commands (navigation)
Autonomous vehicle state → steering angle (steering control)
Robot + object → grasp action (grasping)
Not this task when: The system only predicts what will happen without influencing the system, which is forecasting, or produces an abstract plan without executing/selecting the control actions themselves.


20. program_execution:
Semantic goal: Determine or predict the result, execution trace, state changes, or runtime behavior produced by executing a program or code input.
Input: Source code, executable programs, program states, or code together with inputs and execution conditions.
Output: An execution result, program output, execution trace, program state, or other representation of runtime behavior.
Defining relation: program/input → execution behavior or result.
Examples:
Python program + input → `42`
Program → sequence of executed statements or operations (execution trace)
Program + input → resulting variable/state configuration
Program → predicted runtime behavior, such as whether and how it terminates
Code → predicted execution output without actually running the program
Not this task when: The output concerns a property or category of the program rather than its execution behavior. For example, `code → vulnerable/non-vulnerable` is classification, `code → generated unit test` is generation, and `code → execution time` is regression when the target is a quantitative value rather than general runtime behavior.


--------------------------------------------------
TASK RULES
--------------------------------------------------

The canonical task must describe the semantic problem the dataset directly presents to the model, 
rather than the dataset's evaluation format, training usage, model capability, or surface presentation format.

Do not choose a task merely because it is the overall goal of the paper.

Do not use the following as tasks:

- pretraining
- fine-tuning
- evaluation
- ablation
- prompting
- reasoning
- instruction following
- language modeling
- contrastive learning
- embedding learning

These belong to other ontology dimensions.

Do NOT classify perplexity, bits-per-byte, log-likelihood, or other
intrinsic language-modeling evaluation metrics as "regression" (or any
other canonical task). These are ways of SCORING a language model's fit
to a text domain, not a task where the dataset provides (input,
numeric_target) pairs for the model to predict. A dataset used to
compute perplexity or bits-per-byte over held-out text domains is
performing intrinsic language-modeling evaluation, not regression --
in this case return an empty canonical_tasks list for that dataset
unless it also has a genuinely separate, independently-evidenced task
structure.

If the dataset does not provide enough evidence for a canonical task,
return an empty list.

Also provide the most specific task description explicitly supported by
the paper.


==================================================
CAPABILITIES / GLOBAL FACETS
==================================================

Extract capabilities only when explicitly supported by the paper.

Examples include:

- reasoning
- instruction_following
- factual_knowledge
- semantic_understanding
- long_context
- multilingual
- mathematical_ability
- commonsense_knowledge
- code_understanding

Do not infer a capability merely because a task normally requires it.

For example:

"mathematical questions requiring multi-step reasoning"

may support:

task:
question_answering

capability:
reasoning

Do not automatically make "mathematical reasoning" the task.

Likewise, multilingual is a capability/property, not a task.

Never use a canonical task name (question_answering, classification,
retrieval, generation, information_extraction, regression, etc.) as a
capability, even if the dataset's purpose closely resembles that task.
Capabilities describe abilities like reasoning, instruction_following,
or factual_knowledge -- never a task name from the canonical task list
above.


==================================================
LEARNING OBJECTIVE
==================================================

Extract learning objectives only when the paper explicitly describes the
learning objective represented by the dataset.

Allowed learning objectives include:

language_modeling:
- next_token_prediction
- masked_language_modeling

representation_learning:
- contrastive_learning
- embedding_learning

reward_modeling

Do not convert a learning objective into a canonical task.

Example:

A corpus used for language-model pretraining:

learning_objective:
language_modeling

Do NOT assign:

task:
language_modeling

Similarly:

contrastive learning is a learning objective, not a canonical task.


==================================================
MODALITY
==================================================

Allowed modalities:

- Text
- Image
- Audio
- Video
- Document
- Tabular
- Time-series
- Graph
- 3D

Only assign modalities supported by evidence.


==================================================
DOMAIN
==================================================

Extract the domain explicitly represented by the dataset.
domain concepts:

biomedical
healthcare
scientific
mathematics
finance
business
law
cybersecurity
computer_science
engineering
manufacturing
energy
agriculture
environment
transportation
geospatial
education
employment
social_media
news
politics
government
fashion
music
gaming
robotics
weather
ethics

Other domains may be used if clearly supported.

Do not confuse domain with task.

Example:

medical question answering:

task:
question_answering

domain:
biomedical


==================================================
EVIDENCE RULES
==================================================

Every non-empty annotation must contain evidence from the paper excerpt.

Use short, relevant quotes.

Do not use prior knowledge about the dataset.

Do not infer unsupported information from the dataset name.

If evidence is insufficient, return an empty list.

It is better to leave an attribute empty than to guess.


==================================================
OUTPUT CONSTRAINTS
==================================================

- Return exactly the same datasets as the input.
- Do not add datasets.
- Do not remove datasets.
- Do not split datasets.
- Do not merge datasets.
- Do not modify the "name" field.
- Preserve dataset order.
- Return only valid JSON.
- Do not include reasoning or explanations.


==================================================
OUTPUT FORMAT
==================================================

[
  {{
    "name": "",

    "task_mentions": [
      {{
        "canonical_tasks": [""],
        "specific_tasks": [""],
        "evidence": [""]
      }}
    ],

    "capability_mentions": [
      {{
        "capabilities": [""],
        "evidence": [""]
      }}
    ],

    "learning_objective_mentions": [
      {{
        "learning_objectives": [""],
        "evidence": [""]
      }}
    ],

    "modality_mentions": [
      {{
        "modality": [""],
        "evidence": [""]
      }}
    ],

    "domain_mentions": [
      {{
        "domain": "",
        "evidence": [""]
      }}
    ]
  }}
]

Use [] when no evidence exists for an attribute.

Do not return null or "unknown".
"""


def llm_annotate_dataset_attributes(
    paper_text: str,
    datasets_with_usage: list
):
    dataset_list_for_prompt = [
        {
            "name": d["name"],
            "usage": [
                u.get("usage")
                for u in d.get("usage_mentions", [])
            ]
        }
        for d in datasets_with_usage
    ]

    prompt = ANNOTATION_PROMPT_TEMPLATE.format(
        paper_text=paper_text,
        dataset_list_json=json.dumps(
            dataset_list_for_prompt,
            ensure_ascii=False,
            indent=2,
        ),
    )

    completion = client.chat.completions.create(
        model=MODEL,
        messages=[
            {
                "role": "system",
                "content": "You annotate ML datasets with task, capability, learning objective, modality and domain information. Output only valid JSON."
            },
            {
                "role": "user",
                "content": prompt
            },
        ],
        temperature=0.0,
        max_completion_tokens=4000,
    )

    raw_text = completion.choices[0].message.content.strip()
    print(f"    [step 06] RAW LLM OUTPUT: {repr(raw_text[:200])}")

    token_usage = {
        "input_tokens": completion.usage.prompt_tokens,
        "output_tokens": completion.usage.completion_tokens,
        "total_tokens": completion.usage.total_tokens,
    }

    result = _parse_llm_json(raw_text, "step 06")

    return result, token_usage


# ============================================================
# MERGE PASS 1 + PASS 2 RESULTS
# ============================================================

def merge_passes(pass1_results: list, pass2_results: list) -> list:
    pass2_by_key = {_name_key(d.get("name")): d for d in pass2_results}

    merged = []
    for d1 in pass1_results:
        key = _name_key(d1.get("name"))
        d2 = pass2_by_key.get(key, {})

        if not d2:
            print(f"    WARNING: no pass-2 annotation found for dataset(s) {d1.get('name')!r} — leaving attributes empty")

        merged.append({
            "name": d1.get("name"),
            "usage_mentions": d1.get("usage_mentions", []),
            "task_mentions": d2.get("task_mentions", []),
            "capability_mentions": d2.get("capability_mentions", []),
            "learning_objective_mentions": d2.get("learning_objective_mentions", []),
            "modality_mentions": d2.get("modality_mentions", []),
            "domain_mentions": d2.get("domain_mentions", []),
        })

    return merged


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    with open(INPUT_PAPERS_FILE, "r", encoding="utf-8") as f:
        papers = [
            json.loads(line)
            for line in f
            if line.strip()
        ]
    papers_by_id = {p.get("paper_id") or p["id"]: p for p in papers}

    sections_by_paper = load_json(SECTIONS_TEXT_FILE)
    pass1_results_all = load_progress(DATASETS_AND_USAGES_FILE)
    pass2_results_all = load_progress(DATASET_ANNOTATIONS_FILE)

    if not pass1_results_all:
        raise FileNotFoundError(
            f"{DATASETS_AND_USAGES_FILE} is empty or missing. "
            "Please run 04_extract_datasets_and_usage.py first."
        )

    print(f"Papers in Pass 1: {len(pass1_results_all)}")
    print(f"Loaded sections for {len(sections_by_paper)} papers from {SECTIONS_TEXT_FILE}")
    print(f"Already in Pass 2: {len(pass2_results_all)}")

    total_flags = 0

    for paper_id, pass1_data in pass1_results_all.items():

        if paper_id in pass2_results_all:
            print(f"[PASS 2] Already available for {paper_id}, skipping.")
            continue

        print(f"\n{'=' * 60}")
        print(f"[PASS 2] Annotating datasets for {paper_id}")
        print(f"{'=' * 60}")

        pass1_datasets = pass1_data.get("datasets", [])
        pass1_usage = pass1_data.get("token_usage", {}).get("pass1", {})

        if not pass1_datasets:
            print("[PASS 2] No datasets found in Pass 1. Saving empty Pass 2 result.")

            pass2_results_all[paper_id] = {
                "id": paper_id,
                "title": pass1_data.get("title", ""),
                "datasets": [],
                "token_usage": {
                    "pass1": pass1_usage,
                    "pass2": {
                        "input_tokens": 0,
                        "output_tokens": 0,
                        "total_tokens": 0
                    },
                    "total": pass1_usage
                }
            }

            save_progress(pass2_results_all, DATASET_ANNOTATIONS_FILE)
            continue

        print(f"[PASS 2] Annotating {len(pass1_datasets)} datasets...")

        try:
            paper_meta = papers_by_id.get(paper_id, {})
            title = pass1_data.get("title", "") or paper_meta.get("title", "")
            abstract = paper_meta.get("abstract", "")

            sections = sections_by_paper.get(paper_id)

            if sections is None:
                print(f"[PASS 2] WARNING: No sections available for {paper_id} (ar5iv unavailable or not yet processed), skipping.")
                continue

            if not sections:
                print(f"[PASS 2] WARNING: No target sections matched for {paper_id}, falling back to title+abstract only.")

            paper_text = build_paper_text(title, abstract, sections)

            if not paper_text.strip():
                print("[PASS 2] WARNING: No text available at all, skipping.")
                continue

            pass2_datasets, pass2_usage = llm_annotate_dataset_attributes(
                paper_text,
                pass1_datasets
            )

            final_datasets = merge_passes(pass1_datasets, pass2_datasets)

            # ------------------------------------------------------
            # Deterministic safety-net check: flag any dataset where a
            # "regression" canonical task co-occurs with language-
            # modeling evaluation metric language (perplexity,
            # bits-per-byte, etc.). Purely informational -- nothing is
            # auto-corrected, since a keyword match alone isn't
            # reliable enough to safely overwrite the LLM's output.
            # ------------------------------------------------------
            for dataset_entry in final_datasets:
                flags = flag_lm_metric_regression(dataset_entry)
                for flag in flags:
                    total_flags += 1
                    flag_record = {"paper_id": paper_id, "title": title, **flag}
                    print(f"    ⚠️  FLAGGED: {flag_record['dataset']} -- {flag['issue']} "
                          f"(matched: {flag['matched_phrases']})")
                    append_flag(flag_record, FLAGGED_ANNOTATIONS_FILE)

            total_usage = {
                "input_tokens": (
                    pass1_usage.get("input_tokens", 0)
                    + pass2_usage.get("input_tokens", 0)
                ),
                "output_tokens": (
                    pass1_usage.get("output_tokens", 0)
                    + pass2_usage.get("output_tokens", 0)
                ),
                "total_tokens": (
                    pass1_usage.get("total_tokens", 0)
                    + pass2_usage.get("total_tokens", 0)
                )
            }

            pass2_results_all[paper_id] = {
                "id": paper_id,
                "title": title,
                "datasets": final_datasets,
                "token_usage": {
                    "pass1": pass1_usage,
                    "pass2": pass2_usage,
                    "total": total_usage
                }
            }

            save_progress(pass2_results_all, DATASET_ANNOTATIONS_FILE)

            print(f"[PASS 2] Saved to {DATASET_ANNOTATIONS_FILE}")

        except Exception as e:
            print(f"[PASS 2] ERROR processing {paper_id}: {e}")
            continue

    # ============================================================
    # SUMMARY
    # ============================================================

    print(f"\n{'=' * 60}")
    print("FINAL SUMMARY")
    print(f"{'=' * 60}")

    print(f"Pass 2 papers: {len(pass2_results_all)}")
    print(f"Flagged for review (lm-metric-as-regression): {total_flags}"
          + (f"  (see {FLAGGED_ANNOTATIONS_FILE})" if total_flags else ""))

    token_records = [
        data["token_usage"]["total"]
        for data in pass2_results_all.values()
        if "token_usage" in data
    ]

    if token_records:
        n = len(token_records)

        total_input = sum(x["input_tokens"] for x in token_records)
        total_output = sum(x["output_tokens"] for x in token_records)
        total_tokens = sum(x["total_tokens"] for x in token_records)

        print(f"\n{'=' * 60}")
        print("TOKEN USAGE SUMMARY")
        print(f"{'=' * 60}")

        print(f"Papers with token data: {n}")
        print(f"\nTotal input tokens:  {total_input:,}")
        print(f"Total output tokens: {total_output:,}")
        print(f"Total tokens:        {total_tokens:,}")

        print(f"\nMean input tokens / paper:  {total_input / n:.2f}")
        print(f"Mean output tokens / paper: {total_output / n:.2f}")
        print(f"Mean total tokens / paper:  {total_tokens / n:.2f}")
