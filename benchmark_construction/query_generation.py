"""
Benchmark construction: shared functions of the query generation.

Used by 08_generate_queries.py (writes the queries) and by
utils/thesis_benchmark/build_full_benchmark.py (rebuilds the requirements of the 100-paper
subset in the same format).

A benchmark query consists of two parts:
  1. a natural-language search query that an LLM (GPT-5.2) writes from the title and
     abstract of the paper ONLY (SYSTEM_PROMPT below), as if the paper had not been
     written yet;
  2. a usage block appended rule-based afterwards (append_usage), which lists the usages
     of the paper's research needs. DatasetChat parses this block back
     (benchmark_evaluation/datasetchat/datasetchat_agent.py keeps a copy of
     USAGE_INTENT_DESCRIPTIONS -- keep both in sync).
"""
import json

USAGE_INTENT_DESCRIPTIONS = {
    "pretraining": "pretraining.",
    "training": "supervised/self-supervised model training.",
    "fine_tuning": "supervised fine-tuning or instruction tuning.",
    "evaluation": "evaluation",
    "source": "source datasets that can be combined into a curated dataset.",
}

# usages that never become a research need: a dataset the paper itself creates cannot
# be found on the Hub before the paper is published
SKIP_USAGE_DEFAULT = {"data_collection"}

SYSTEM_PROMPT = """You are an assistant helping researchers formulate realistic search queries from research ideas.

Your task is to convert a paper title and abstract into ONE realistic natural-language search query.

Assume the paper has not been written yet.
The researcher only has the research idea described in the abstract and wants to find data that would enable this research.

Instructions

1. Read the title and abstract carefully.

2. Identify the central research objective.

3. Think about what kind of information or data a researcher would need to pursue this research.

4. Write ONE concise search query that expresses this information need.

The query should primarily reflect the research objective and why data is needed, rather than describing the datasets themselves.

A good query naturally communicates:
- the research topic,
- the scientific objective,
- important constraints explicitly mentioned in the abstract,
- and the intended use of the data.

The query should sound like something a researcher would naturally type into a dataset repository or search engine when starting a new research project.

Prefer information-need formulations such as:
- Looking for ...
- Need ...
- Seeking ...
- Searching for ...
- Large collections of ...
- Benchmark data for ...

Avoid research-question formulations such as:
- "How can ..."
- "Can we ..."
- "Is it possible to ..."

Also avoid:
- summarizing the abstract,
- listing every technical detail,
- inventing information not supported by the abstract,
- mentioning dataset names,
- mentioning benchmark names,
- referring to "this paper" or its authors.

Keep the query concise (1–2 sentences). Include only the information that would naturally appear in an initial search query.

Return only valid JSON:

{
  "query": "<search query>"
}

Example queries:

{
  "query": "Need datasets containing diverse mathematical educational text to investigate automatic data selection for continual language model pretraining and improved mathematical reasoning without manual data annotation."
},

{
  "query": "Looking for large-scale text and code datasets to study efficient large language model inference, including adaptive computation and early-exit strategies, with data covering diverse generation, structured language understanding, and instruction-based tasks."
}
"""


_client = None


def client():
    """OpenAI client, created on first use (importing this module needs no API key)."""
    global _client
    if _client is None:
        from dotenv import load_dotenv
        from openai import OpenAI
        load_dotenv()
        _client = OpenAI()
    return _client


def build_prompt(title, abstract):
    return f"Title:\n{title}\n\nAbstract:\n{abstract}"


def extract_json(text):
    text = text.strip()
    if text.startswith("```"):
        text = text.strip("`")
        if text.lower().startswith("json"):
            text = text[4:].strip()
    return json.loads(text[text.find("{"):text.rfind("}") + 1])


def call_llm(title, abstract, model):
    """-> ({"query": ...}, token usage)"""
    r = client().chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": build_prompt(title, abstract)},
        ],
        temperature=0.7,
        max_completion_tokens=300,
    )
    result = extract_json(r.choices[0].message.content)
    usage = {
        "input_tokens": r.usage.prompt_tokens if r.usage else None,
        "output_tokens": r.usage.completion_tokens if r.usage else None,
        "total_tokens": r.usage.total_tokens if r.usage else None,
    }
    return result, usage


def active_usages(groups):
    """Usages of a paper that become research needs: not skipped and with datasets."""
    return [u for u, g in groups.items() if u not in SKIP_USAGE_DEFAULT and g.get("datasets")]


def append_usage(query, usages):
    if not usages:
        return query.strip()
    lines = [query.strip(), "", "Find datasets for the following purposes:"]
    for u in usages:
        if u in USAGE_INTENT_DESCRIPTIONS:
            lines.append(f"- {USAGE_INTENT_DESCRIPTIONS[u]}")
    return "\n".join(lines)


def collect_requirements(groups, active):
    """The full usage group of every active usage (datasets, annotations and the
    requirement profile "llm_gold_labels" of construction step 07). Stored with the query
    for reference only: scoring reads the requirement profiles from the step-08 file."""
    return {u: groups[u] for u in active}
