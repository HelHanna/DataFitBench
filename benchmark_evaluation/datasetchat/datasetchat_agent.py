"""
DatasetChat: knowledge-graph-based dataset retrieval agent.

Called by benchmark_evaluation/01_run_retrieval.py with --system kg.

Flow:
  1. usage detection    Deterministic, no LLM call: parses the usage block that
                         benchmark_construction/08_generate_queries.py appends to every
                         benchmark query. Falls back to a fixed default pair if the
                         block is missing.
  2. retrieve           query_understanding_agent, one call for all usages: the model
                         sees the usage list and decides which search tool(s)
                         (hub_repo_search or hf_fs) to call with which arguments; Python
                         executes exactly that decision. Every dataset found becomes a
                         candidate for every usage; the judgement (step 4) decides
                         which usage a dataset fits.
  3. expand             expansion of the knowledge graph from the seed datasets, gated
                         per SETTINGS (see below):
                          - structural expansion via arxiv:<id> tags (paper nodes, no LLM)
                          - tag_selection_agent: the LLM picks tags of the datasets found
                          - semantic_paper_search_agent: the model decides the hf_fs search
                            over hf://papers (limit set to 120); the datasets linked to the
                            papers are found with the same arxiv-tag filter as above
                          - tag_matching_agent: the LLM picks tags from a fixed vocabulary
                            (fallback only)
  4. judge              per usage: pre-filter in batches, then deep judgement of
                         borderline candidates on their dataset card (hub_repo_details)
  5. rank               score = 0.6 confidence + 0.25 authority + 0.15 recency (no LLM)
                         -> usage_groups JSON

Ablation ladder (SETTINGS) -- each row adds one component:
  s0    : no expansion (usage detection -> retrieve -> judge -> rank)
  s1_1  : + structural (arxiv-tag) expansion, no LLM cost
  s1    : + tag_selection_agent
  s2    : + semantic_paper_search_agent for every usage
  s2b   : as s2, but the paper search only as fallback (usage < MIN_DATASETS_PER_USAGE)
  s3    : full cascade: s1 expansion, then paper search (fallback 1),
          then tag_matching_agent (fallback 2, only if still too few candidates)

The judge flag is a second ablation axis, crossed with every row above (12 settings:
6 expansion levels x judge on/off; "_nj" = no judge). Without the judge, every candidate
gets the fixed confidence NO_JUDGE_CONFIDENCE, so the ranking depends only on authority
(downloads/likes) and recency. The number of candidates (MAX_CANDIDATES) is the same in
both cases, so the comparison isolates the judgement itself.

The retrieval and the paper search are real (non-streamed) tool calls; tag selection,
tag matching and the judgement steps are JSON-only LLM calls.

Entry point: run_agent_kg(...) has the same signature and return value as the agentic
baseline in 01_run_retrieval.py, plus a `setting` argument that selects a row of SETTINGS.
"""
import asyncio
import json
import logging
import math
import re
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone

from huggingface_hub import HfApi
try:  # huggingface_hub >= 0.23
    from huggingface_hub.errors import RepositoryNotFoundError, HFValidationError
except ImportError:  # older versions
    from huggingface_hub.utils import RepositoryNotFoundError, HFValidationError

from common import (LLM, USAGES, USAGE_DEFINITIONS, sum_tokens, tool_schema,
                    mcp_tool_to_openai_schema, McpConnection, hf_token, call_tool_robust,
                    ToolInfraError, TOOL_RETRY_BACKOFF_S, is_empty_result, save_jsonl_line)
from datasetchat.knowledge_graph import KnowledgeGraph, KnowledgeNode, NodeType, RelationType

logger = logging.getLogger(__name__)


# ---------------- configuration ----------------
MCP_LIMIT = 200         # defensive ceiling only, not a design choice -- guards against
                        # extract_dataset_ids (unverified regex parsing of hub_repo_search's
                        # output) over-matching and triggering a wasted flood of dataset_info
                        # calls. NOT meant to throttle how much retrieve() gathers: the model
                        # decides how many searches to run and how many results to request per
                        # search; the real, deliberate cost control is MAX_CANDIDATES below,
                        # which caps what's actually spent on the expensive step (LLM judging).
SEED_COUNT = 5          # seeds per usage used for KG expansion
ARXIV_LIMIT = 10
TAG_LIMIT = 10
TAGS_TO_SELECT = 3
MAX_ARXIV_TASKS = 10
MAX_EXPANSION_NODES = 40
TAG_MATCH_TO_SELECT = 3
PAPER_SEARCH_LIMIT = 120    # HF's own server-side ceiling for hf_fs paper search results --
                            # this is not an extra cap we impose, just the real limit; we
                            # want every paper the model's search returns, up to that.
MIN_DATASETS_PER_USAGE = 3  # below this, semantic_paper_search_agent kicks in for that usage

# TODO: placeholders carried over from the old prototype (`sample_tags`) — replace with a
# curated tag taxonomy relevant to your thesis's task categories.
# PLACEHOLDER_TAGS = ["translation", "european", "speech", "sentence-transformers",
#                      "ukrainian", "russia", "conflict", "math", "reasoning"]

PLACEHOLDER_TAGS = ['time-series', 'health', 'medical', 'education', 'reasoning', 'finance', 
 'employment', 'biology', 'multimodal', 'instruction-tuning', 'agriculture', 
 'economics-finance', 'speech', 'chemistry', 'robotis', 'manipulation', 'agent', 
 'tool-use', 'climate', 'retrieval', 'imitation-learning', 'safety', 'business-data', 
 'agents', 'energy', 'education-statistics', 'world-bank-education-statistics', 
 'healthcare', 'music', 'cybersecurity', 'security', 'transport', 'knowledge-graph', 
 'fine-tuning', 'ai-safety', 'demographics', 'embeddings', 'pretraining', 'alignment', 
 'clinical', 'physics', 'science', 'mathematics', 'vision-language', 'agriculture-food', 
 'web-nodes', 'code-generation', 'demographics-social', 'classification', 'multi-turn', 
 'provenance', 'culture', 'news', 'ai', 'environment', 'inference', 'astronomy', 
 'dialogue', 'python', 'weather', 'information-retrieval', 'tool-calling', 'agentic', 
 'instruction-following', 'software-engineering', 'climate-environment', 
 'finance-and-trade', 'embodied-ai', 'african-languages', 'eval', 'forecasting', 
 'segmentation', 'logic', 'long-context', 'traces', 'entity-connections', 
 'clinical-trials', 'uv-script', 'biomedical', 'business', 'preference', 
 'autonomous-driving', 'climate-weather', 'eth-zurich-weather-and-climate-risks', 
 'emotion', 'image-text', 'retrieval-augmented-generation', 'fashion', 'protein', 
 'history', 'speech-recognition', 'visual', 'social-media', 'anomaly-detection', 
 'lead-generation', 'conversational-ai', 'images', 'vision', 'transportation', 
 'pointcloud-text', 'sentence-transformers', 'sports', 'video-generation', 'robustness', 
 'document-processing', 'email-marketing', 'theorem-proving', 'supervised-fine-tuning', 
 'conversation', 'agentic-ai', 'agriculture-ressources-hydrauliques-et-peche-maritime', 
 'video-text', 'disease', 'literature', 'spatial-reasoning', 'hallucination', 'training', 
 'trajectories', 'audio-video', 'image-audio', 'instruction', 'vision-language-action', 
 'multimodal3', 'graphrag', 'image-depth', 'text-tabular', 'document-understanding', 
 'unemployment', 'earnings', 'sentiment', 'text-to-sql', 'stable-diffusion', 'e-commerce', 
 'audio-text', 'social', 'conflict', 'psychology', 'low-resource-language', 'environment-and-natural-resources', 
 'agent-trajectories', 'politics', 'recommendation', 'drug-discovery', 'traffic', 'language', 
 'official-texts', 'claude-code', 'temporal', 'object detection', 'philosophy', 'point-cloud', 
 'gaming', 'engineering', 'navigation', 'code-as-policies', 'transcript', 'image-generation', 
 'test', 'fairness', 'bias', 'linguistics', 'ministere-de-l-agriculture-des-ressources-hydrauliques-et-de-la-peche', 
 'regulatory', 'depth', 'generative-ai', 'production', 'manufacturing', 'prompt-engineering', 'semantic-search', 
 'geography', 'satellite-imagery', 'conversations', 'image classification', 'detection', 'video-understanding', 
 'structured-output', 'graph', 'grounding', 'speech-to-text', 'trajectory', 'image-editing', 'regression', 
 'planning', 'predictions', 'elections', 'audiobook', 'instruct', 'business-email-list', 'transcription', 
 'information-extraction', 'vulnerability', 'educational', 'binary-classification', 'visual-reasoning', 
 'deep-reinforcement-learning', 'degen_test_1_countdown', 'document-ai', 'marketing', 'mathematical-reasoning', 
 'ethics', 'web', 'books', 'decision-making', 'robot-manipulation', 'speech-synthesis', 'toxicity', 'preference-learning', 
 'llm-safety', 'contrastive', 'contrastive-learning', 'hallucination-detection', 'fashion image', 'fashion product', 
 'vision-language-model', '3d-reconstruction', 'agriculture-livestock', 'reward-model', 'offline-reinforcement-learning', 
 'personal-finance', 'climate-change', 'construction', 'vision-language-models', 'counterfactual', 'digital-humanities', 
 'hydrographie', 'nsfw', 'low-resource-languages', 'temporal-reasoning', 'charts', 
 'food-and-agriculture-organization-fao-of-the-united-nations', 'motion-capture', 'reasoning_malleability', 
 'demography-and-employment', 'government-data', 'community', 'verification', 'cartographie', 'text-recognition',
 'countdown', 'markets', 'preference-data', 'problem-solving', 'table-tbl', 'animals', 'mesh', 
 'speech recognition', 'agent-safety', 'scientific-papers', 'historical-documents', 'javascript', 
 'scientific-reasoning', 'semantic-web', 'textile', 'java', 'lexicography', 'embedding', 'llm-outputs', 
 'light', 'visual-grounding', 'ecology', 'quantitative-finance', 'handwriting', 'large-language-models', 'physical-ai']

MAX_CANDIDATES = 30     # candidates judged per usage
JUDGE_BATCH = 12
KEEP_CONF = 0.4         # pre-filter keeps relevant items >= this
SURE_CONF = 0.75        # >= this: no deep judgement needed
MAX_DEEP = 5            # deep-judged datasets per usage
MIN_CONFIDENCE = 0.5    # final threshold
NO_JUDGE_CONFIDENCE = 1.0  # fixed confidence used when settings.judge=False (see judge_all).
                           # Always >= MIN_CONFIDENCE, so every candidate passes the final
                           # gate unfiltered; ranking is then driven purely by authority
                           # (downloads/likes) + recency, with no relevance signal at all --
                           # isolates whether judging adds value over "just take what was
                           # found and sort by popularity/freshness."
TOP_K = 5
DETAIL_CHARS = 1500
W_SEM, W_AUTH, W_REC = 0.6, 0.25, 0.15


# ---------------- deterministic usage detection ----------------
# Reproduced from benchmark_construction/query_generation.py's USAGE_INTENT_DESCRIPTIONS. That
# script's append_usage() writes this exact, program-generated block onto every benchmark
# query -- never paraphrased by an LLM -- so parsing it back out is fully reliable and needs
# no model call at all. KEEP THIS IN SYNC if that script's dict ever changes. Note "ablation"
# and "data_collection" never appear (the generator skips/omits them), so our parser will
# never emit "ablation" either -- that's correct, not a gap, and USAGES/USAGE_DEFINITIONS in
# common.py are left untouched since they're shared with baseline's prompt.
USAGE_INTENT_DESCRIPTIONS = {
    "pretraining": "pretraining.",
    "training": "supervised/self-supervised model training.",
    "fine_tuning": "supervised fine-tuning or instruction tuning.",
    "evaluation": "evaluation",
    "source": "source datasets that can be combined into a curated dataset.",
}
_DESC_TO_USAGE = {v: k for k, v in USAGE_INTENT_DESCRIPTIONS.items()}
_USAGE_BLOCK_MARKER = "Find datasets for the following purposes:"
DEFAULT_USAGES = ["training", "evaluation"]  # used only if the block below is absent entirely


def detect_usages_deterministic(query):
    """Parse the literal usage block append_usage() appends to every benchmark query --
    no LLM call, since this text is never paraphrased. Returns [] if the marker isn't
    present at all (e.g. a query from some other source); run() falls back to
    DEFAULT_USAGES in that case, still without any LLM call."""
    if _USAGE_BLOCK_MARKER not in query:
        return []
    tail = query.split(_USAGE_BLOCK_MARKER, 1)[1]
    found = []
    for line in tail.splitlines():
        line = line.strip()
        if not line.startswith("-"):
            if line:  # a non-bullet, non-empty line ends the block
                break
            continue
        usage = _DESC_TO_USAGE.get(line[1:].strip())
        if usage and usage not in found:
            found.append(usage)
    return found


# ---------------- ablation settings ----------------
@dataclass(frozen=True)
class Settings:
    name: str
    structural: bool = False             # arxiv:<id> tag expansion (no LLM call)
    tag_selection: bool = False          # tag_selection_agent (data-driven, from found datasets)
    paper_search: str = "off"            # "off" | "always" | "fallback"
    tag_matching_fallback: bool = False  # tag_matching_agent -- fallback tier only, never "always"
    judge: bool = True                   # False -> skip _prefilter/_deep_judge entirely (see
                                          # judge_all): every candidate gets NO_JUDGE_CONFIDENCE
                                          # instead of a real relevance score. Orthogonal to the
                                          # expansion knobs above -- combine with any of them.


SETTINGS = {
    "s0":     Settings("s0"),
    "s0_nj":  Settings("s0_nj", judge=False),
    "s1_1":   Settings("s1_1", structural=True),
    "s1_1_nj": Settings("s1_1_nj", structural=True, judge=False),
    "s1":     Settings("s1", structural=True, tag_selection=True),
    "s1_nj":  Settings("s1_nj", structural=True, tag_selection=True, judge=False),
    "s2":     Settings("s2", structural=True, tag_selection=True, paper_search="always"),
    "s2_nj":  Settings("s2_nj", structural=True, tag_selection=True, paper_search="always",
                       judge=False),
    "s2b":    Settings("s2b", structural=True, tag_selection=True, paper_search="fallback"),
    "s2b_nj": Settings("s2b_nj", structural=True, tag_selection=True, paper_search="fallback",
                       judge=False),
    "s3":     Settings("s3", structural=True, tag_selection=True, paper_search="fallback",
                       tag_matching_fallback=True),
    "s3_nj":  Settings("s3_nj", structural=True, tag_selection=True, paper_search="fallback",
                       tag_matching_fallback=True, judge=False),
}
DEFAULT_SETTING = "s3"

# ---------------- prompts ----------------
QUERY_UNDERSTANDING_SYSTEM = """You are a Query Understanding and Tool Selection Agent for the
Hugging Face Hub. You are given a research query and the full list of dataset usages it needs
(e.g. training, evaluation, pretraining). Decide the best search tool(s) and arguments to find
Hugging Face datasets that could serve these usages -- use hub_repo_search, or hf_fs to search
hf://datasets. If the usages plausibly need meaningfully different kinds of data (e.g. a large
pretraining corpus versus a small evaluation benchmark), call the tool more than once with
different, well-chosen queries; otherwise one good search is enough. A short, specific query
works better than the full research question verbatim. Do not answer in prose -- call at least
one tool."""

PAPER_SEARCH_SYSTEM = """You are a research assistant. You are given a research query and ONE
specific dataset usage. Find Hugging Face papers relevant to that usage using the hf_fs tool to
search hf://papers -- natural-language queries work well here, unlike dataset search.
Search broadly: request a generous limit (up to 120, the server's own maximum) so no relevant
paper is missed, rather than a small curated handful.
Do not answer in prose -- call the tool."""

TAG_SYSTEM = """You select Hugging Face dataset tags that help find more datasets relevant to a research query.
Return ONLY JSON: {"tags":["..."]}. Use only tags from the provided list, at most the requested number."""

JUDGE_SYSTEM = """You judge whether Hugging Face datasets fit a research query for ONE specific usage.
Return ONLY JSON: {"results":[{"id":"org/name","relevant":true,"confidence":0.0}]}
Use only ids from the candidate list. confidence is in [0,1]."""

DEEP_SYSTEM = """You re-judge borderline Hugging Face datasets using their dataset card/README.
Return ONLY JSON: {"results":[{"id":"org/name","relevant":true,"confidence":0.0}]}
Use only ids from the candidate list. confidence is in [0,1]."""

TAG_MATCH_SYSTEM = """Given a research query and one dataset usage, pick up to 3 relevant tags
from the provided fixed tag list. If none fit well, return an empty list.
Return ONLY JSON: {"tags":["..."]}. Use only tags from the provided list."""

# ---------------- helpers ----------------
URL_ID_RE = re.compile(r"(?:huggingface\.co|hf\.co)/datasets/([\w.-]+/[\w.-]+)")
# hf_fs (hub_repo_search / ls / cat output) uses hf:// URIs, not https:// links
HF_URI_DATASET_RE = re.compile(r"hf://datasets/([\w.-]+/[\w.-]+)")
BARE_ID_RE = re.compile(r"(?<![\w./-])([A-Za-z0-9][\w.-]*/[A-Za-z0-9][\w.-]*)(?![\w/-])")


def extract_dataset_ids(text, limit):
    """Best-effort id extraction from MCP text output (hub_repo_search text, or hf_fs
    ls/search/cat output). Candidates are validated afterwards via dataset_info, so false
    positives only cost a cheap 404. Unverified against the live server's exact formats --
    check tool_calls_log if a call keeps returning zero ids."""
    found = URL_ID_RE.findall(text) + HF_URI_DATASET_RE.findall(text)
    found += [m for m in BARE_ID_RE.findall(text)
              if not m.startswith(("huggingface.co", "hf.co", "http", "hf:"))]
    seen, out = set(), []
    for i in found:
        i = i.rstrip(".-,")
        if "/" in i and i not in seen:
            seen.add(i)
            out.append(i)
    return out[:limit]


# ---- hf_fs `search` markdown-table parser --------------------------------
# Verified against real `hf_fs search hf://papers|hf://datasets` output.
# Row shape: "| Type | Path | URI | Target | Details |", Details is a comma-separated
# key=value list (title=..., summary=..., upvotes=..., created=... for papers;
# repo=..., likes=..., downloads=..., updated=... for datasets). Values may themselves
# contain commas, so splitting must only break on ", <knownlike>key=" boundaries --
# a naive ",".split() cuts titles/summaries in half.
HF_FS_ROW_RE = re.compile(
    r"^\|\s*(\w+)\s*\|\s*(.*?)\s*\|\s*(hf://\S+)\s*\|\s*(.*?)\s*\|\s*(.*?)\s*\|\s*$",
    re.MULTILINE)
# Markdown-escapes special chars (e.g. "my\_dataset") in the Path column.
MD_UNESCAPE_RE = re.compile(r"\\([_*\[\]()~`>#+\-=|{}.!])")
# NOTE: the space after the comma below must be a literal " ", not "\s*" -- \s* can
# backtrack to zero-width, which lets the lookahead dodge past a real "key=" boundary
# and re-merges two fields into one. Cost me a debugging round; keep it literal.
HF_FS_FIELD_RE = re.compile(r'(\w+)=([^,]+(?:, (?!\w+=)[^,]+)*)')


def parse_hf_fs_table(text):
    """Parse hf_fs `search` markdown-table output into a list of dicts:
    {"type", "id", "uri", "raw_details", <parsed key=value fields...>}.
    Unknown/absent fields are simply missing from the dict -- use .get()."""
    rows = []
    for rtype, path, uri, _target, details in HF_FS_ROW_RE.findall(text):
        row = {"type": rtype, "id": MD_UNESCAPE_RE.sub(r"\1", path), "uri": uri,
               "raw_details": details}
        for key, val in HF_FS_FIELD_RE.findall(details):
            row[key] = val.strip()
        rows.append(row)
    return rows


def _force_paper_search_limit(call, limit=None):
    """Rewrite a model-chosen hf_fs `search hf://papers ...` call to request `limit`
    results, discarding whatever --limit (if any) the model supplied. Only ~25% of papers
    have any linked dataset at all (verified empirically), so a small limit silently
    starves semantic_paper_search_agent; the model still decides the query text and
    whether to search papers at all -- this only overrides the one numeric constant we
    already know the right value for. No-op for any other tool/scope."""
    limit = PAPER_SEARCH_LIMIT if limit is None else limit
    if call.get("name") != "hf_fs":
        return call
    ops = (call.get("args") or {}).get("operations")
    if not isinstance(ops, list):
        return call
    new_ops, changed = [], False
    for op in ops:
        if isinstance(op, dict) and op.get("cmd") == "search":
            op_args = list(op.get("args") or [])
            if op_args and op_args[0] == "hf://papers":
                cleaned, skip = [], False
                for a in op_args:
                    if skip:
                        skip = False
                        continue
                    if a == "--limit":
                        skip = True
                        continue
                    cleaned.append(a)
                op = {**op, "args": cleaned + ["--limit", str(limit)]}
                changed = True
        new_ops.append(op)
    if not changed:
        return call
    return {**call, "args": {**call["args"], "operations": new_ops}}


def to_record(ds):
    card = getattr(ds, "card_data", None)
    pretty = getattr(card, "pretty_name", None) if card else None
    desc = getattr(ds, "description", None) or ""
    return {
        "id": ds.id,
        "downloads": ds.downloads or 0,
        "likes": ds.likes or 0,
        "updatedAt": getattr(ds, "last_modified", None),
        "tags": list(ds.tags or []),
        "description": ((f"{pretty}: " if pretty else "") + desc)[:300],
    }


def authority(rec, max_dl, max_likes):
    dl = math.log1p(rec["downloads"]) / max(math.log1p(max_dl), 1e-9)
    lk = math.log1p(rec["likes"]) / max(math.log1p(max_likes), 1e-9)
    return 0.5 * dl + 0.5 * lk


def recency(updated):
    if not updated:
        return 0.0
    if updated.tzinfo is None:
        updated = updated.replace(tzinfo=timezone.utc)
    days = max((datetime.now(timezone.utc) - updated).days, 0)
    return math.exp(-days / 730)


def _conf_dict(data, valid_ids):
    """Parse {"results":[{"id","relevant","confidence"}]} -> {id: confidence} for relevant ids."""
    out = {}
    items = data.get("results", []) if isinstance(data, dict) else []
    for item in items:
        try:
            if item.get("id") in valid_ids and item.get("relevant") in (True, "yes", "true", "True"):
                out[item["id"]] = float(item.get("confidence", 0.0))
        except Exception:
            continue
    return out


# ---------------- agent ----------------
def _hf_status(e):
    return getattr(getattr(e, "response", None), "status_code", None)


def _is_not_found(e):
    """A genuine 'this repo/id does not exist' answer -> validation miss (NOT infrastructure).
    Must be checked BEFORE any network check: RepositoryNotFoundError is an OSError."""
    return isinstance(e, (RepositoryNotFoundError, HFValidationError)) or _hf_status(e) == 404


class KGAgent:
    def __init__(self, llm: LLM, conn, tool_props: dict, retrieval_tools=None, paper_tools=None,
                 tool_cache=None, cache_path=None):
        self.llm = llm
        self.conn = conn                  # McpConnection (session + token)
        self.session = conn.session if conn is not None else None
        self.tool_cache = tool_cache      # shared with the baseline (same key + format)
        self.cache_path = cache_path
        self.n_tool_infra_retries = 0     # MCP calls retried transparently (never seen as errors)
        self.n_hf_infra_retries = 0       # HfApi calls retried transparently
        self.n_tool_model_errors = 0      # MCP errors caused by the call itself (e.g. bad args)
        self.tool_props = tool_props      # {tool_name: set(param names)}
        # OpenAI-schema tool subsets offered to the two tool-calling steps -- restricted to
        # what each step is meant to use (matches the original app's per-agent tool scoping)
        self.retrieval_tools = retrieval_tools or []   # query_understanding_agent: hub_repo_search, hf_fs
        self.paper_tools = paper_tools or []           # semantic_paper_search_agent: hf_fs only
        self.api = HfApi()                # uses HF_TOKEN from the environment if set
        self.kg = KnowledgeGraph()
        self.log = []                     # tool call log (benchmark format)
        self.usage_hits = {}              # usage -> ordered dataset ids from direct retrieval
        self.details_cache = {}
        self._hf_sem = asyncio.Semaphore(8)
        # MCP calls had no concurrency cap at all before -- harmless while paper search was
        # capped at 5, but now that it can `ls` up to PAPER_SEARCH_LIMIT (120) papers in one
        # asyncio.gather, an unthrottled fan-out would fire up to 120 simultaneous requests
        # at the HF MCP server. This limits it without discarding any papers.
        self._mcp_sem = asyncio.Semaphore(15)

    # ----- tool wrappers -----
    async def mcp_call(self, name, wanted_args, caller=None):
        """MCP call with the shared retry layer. Infrastructure errors are retried and, if
        they persist, raised as ToolInfraError (sample is redone) -- never returned as an
        empty result. Errors caused by the call itself (bad args) -> logged, None.
        An empty search result is a normal result. Shares the tool cache with the baseline."""
        props = self.tool_props.get(name)
        args = {k: v for k, v in wanted_args.items() if not props or k in props}
        entry = {"name": name, "arguments": args, "error": None, "error_kind": None,
                 "source": "mcp", "caller": caller, "cached": False, "empty_result": None,
                 "infra_retries": 0, "infra_errors": []}
        self.log.append(entry)
        if props is None:
            entry["error"] = "tool not offered by the MCP server"
            entry["error_kind"] = "model"
            self.n_tool_model_errors += 1
            return None
        key = json.dumps([name, args], sort_keys=True)
        if self.tool_cache is not None and key in self.tool_cache:
            entry["cached"] = True
            text = "\n".join(json.loads(self.tool_cache[key]))
        else:
            async with self._mcp_sem:
                kind, texts = await call_tool_robust(self.conn, name, args, entry,
                                                     allow_reconnect=False)
            self.n_tool_infra_retries += entry["infra_retries"]
            if kind == "model_error":
                entry["error"] = f"tool returned error: {texts[0][:300]}"
                entry["error_kind"] = "model"
                self.n_tool_model_errors += 1
                return None
            text = "\n".join(texts)
            if self.tool_cache is not None:
                out = json.dumps(texts, ensure_ascii=False)
                self.tool_cache[key] = out
                if self.cache_path:
                    save_jsonl_line(self.cache_path, {"key": key, "output": out})
        entry["empty_result"] = is_empty_result(text)
        return text

    async def hf_call(self, name, args, fn, quiet=False, caller=None):
        """HfApi call. 'Not found' (404 / invalid id) is a real answer: validation miss
        (quiet) or logged error. EVERYTHING else (429 rate limit, 5xx, network, timeouts,
        401/403 token problems) is infrastructure: retried with backoff, and if it persists
        raised as ToolInfraError -- a rate limit must never silently drop real datasets."""
        entry = {"name": name, "arguments": args, "error": None, "source": "hf_api",
                 "caller": caller, "infra_retries": 0, "infra_errors": []}
        self.log.append(entry)
        last = None
        for attempt in range(len(TOOL_RETRY_BACKOFF_S) + 1):
            if attempt > 0:
                entry["infra_retries"] += 1
                self.n_hf_infra_retries += 1
                entry["infra_errors"].append(str(last)[:300])
                await asyncio.sleep(TOOL_RETRY_BACKOFF_S[attempt - 1])
            try:
                async with self._hf_sem:
                    return await asyncio.to_thread(fn)
            except Exception as e:
                if _is_not_found(e):
                    if quiet:
                        entry["note"] = f"validation miss: {type(e).__name__}"
                    else:
                        entry["error"] = f"{type(e).__name__}: {str(e)[:300]}"
                    return None
                last = f"{type(e).__name__} (status {_hf_status(e)}): {str(e)[:200]}"
        raise ToolInfraError(f"HfApi {name}: infra failure after {len(TOOL_RETRY_BACKOFF_S)} "
                             f"retries: {last}")

    async def hf_filter(self, flt, limit, caller):
        return await self.hf_call(
            "list_datasets", {"filter": flt, "limit": limit},
            lambda: [to_record(d) for d in self.api.list_datasets(
                filter=flt, sort="downloads", limit=limit, full=True)],
            caller=caller,
        ) or []

    async def hf_fs_call(self, operations, caller=None):
        return await self.mcp_call("hf_fs", {"operations": operations}, caller=caller)

    async def execute_tool_calls(self, tool_calls, caller, want="both", limit=None):
        """Execute EXACTLY the tool calls the model chose (name + args) -- this is the whole
        point of restoring real tool-calling: Python doesn't decide the search here, it only
        dispatches by tool name and parses whatever comes back. `want` skips unnecessary work:
        "datasets" (retrieval step) skips hub_repo_search parsing of paper-shaped hits (there
        are none) and papers are never collected; "papers" (paper search step) skips validating
        any dataset ids a hf_fs call might have returned by mistake, since they'd be discarded
        anyway. Unknown tool names (the model hallucinating a tool) are logged, not executed.
        `limit` (default MCP_LIMIT) is a defensive ceiling, not a deliberate throttle -- see
        MCP_LIMIT's definition. It is NOT how retrieval thoroughness is controlled; that's the
        model's own call (how many searches, how many results per search), and the real
        cost-control lever is MAX_CANDIDATES downstream, in judge_all()."""
        limit = MCP_LIMIT if limit is None else limit
        dataset_ids, paper_rows = [], []
        for call in tool_calls:
            name, args = call.get("name"), call.get("args") or {}
            if name == "hf_fs":
                text = await self.mcp_call("hf_fs", args, caller=caller)
                if not text:
                    continue
                rows = parse_hf_fs_table(text)
                if want in ("datasets", "both"):
                    dataset_ids += [r["id"] for r in rows if r["type"] == "repo"]
                if want in ("papers", "both"):
                    paper_rows += [r for r in rows if r["type"] == "paper"]
            elif name == "hub_repo_search":
                if want == "papers":
                    continue  # this tool only ever yields dataset-shaped ids -- nothing to collect
                text = await self.mcp_call("hub_repo_search", args, caller=caller)
                if text:
                    dataset_ids += extract_dataset_ids(text, limit)
            else:
                self.log.append({"name": name, "arguments": args, "source": "mcp", "caller": caller,
                                 "error": "model chose a tool outside the offered subset"})

        dataset_ids = list(dict.fromkeys(dataset_ids))[:limit]  # de-dup, keep order, defensive cap
        recs = await asyncio.gather(*[
            self.hf_call("dataset_info", {"id": i},
                         lambda i=i: to_record(self.api.dataset_info(i)), quiet=True,
                         caller=f"{caller}.validate")
            for i in dataset_ids]) if dataset_ids else []
        return [r for r in recs if r], paper_rows

    # ----- graph helpers -----
    def add_dataset(self, rec, usages):
        node = KnowledgeNode(id=rec["id"], type=NodeType.DATASET, metadata=rec,
                             tags=set(rec.get("tags", [])), usages=set(usages))
        return self.kg.add_node(node)

    # ----- step 2: retrieval -- query_understanding_agent (real tool-calling, unified) -----
    async def retrieve(self, query, usages):
        """One tool-calling turn covering ALL usages at once (not one per usage): the model
        sees the full usage list and decides how many searches to run, with what queries, and
        how many results to request per search -- none of that is capped by us; only judging
        (the expensive, LLM-costing step) has a deliberate limit, via MAX_CANDIDATES. Every
        dataset found becomes a shared candidate for EVERY usage (tagged with all of them);
        the per-usage judge step (which already exists regardless) is what actually decides
        usage-fit, which is a more natural place for that distinction than an artificial
        per-usage search silo -- a dataset useful for both training and evaluation is no
        longer at risk of being missed for one just because that usage's search used
        different words."""
        if not self.retrieval_tools:  # MCP unavailable -- see extra.mcp_error
            self.usage_hits = {u: [] for u in usages}
            return
        calls = await self.llm.tool_call(
            QUERY_UNDERSTANDING_SYSTEM,
            f"Research query: {query}\nUsages needed: {', '.join(usages)}\n{USAGE_DEFINITIONS}",
            tools=self.retrieval_tools, tag="query_understanding")
        recs, _papers = await self.execute_tool_calls(calls, caller="query_understanding_agent",
                                                        want="datasets")
        seen, out = set(), []
        for r in recs:
            if r["id"] not in seen:
                seen.add(r["id"])
                out.append(r)
        ids = [r["id"] for r in out]
        for r in out:
            self.add_dataset(r, usages)
        self.usage_hits = {u: list(ids) for u in usages}

    # ----- step 3a: structural expansion via arxiv:<id> tags (no LLM call) -----
    def _arxiv_link_tasks(self, seeds):
        tasks = []
        seen_papers = set()
        for sid, usages in seeds.items():
            node = self.kg.nodes[sid]
            for tag in sorted(t for t in node.tags if t.startswith("arxiv:"))[:2]:
                pid = tag[len("arxiv:"):]
                paper = self.kg.add_node(KnowledgeNode(pid, NodeType.PAPER, metadata={"tag": tag}))
                self.kg.add_edge(node, paper, RelationType.HAS_PAPER)
                if pid in seen_papers or len(seen_papers) >= MAX_ARXIV_TASKS:
                    continue
                seen_papers.add(pid)
                tasks.append({"src": paper, "relation": RelationType.HAS_DATASET,
                              "usages": set(usages),
                              "coro": self.hf_filter(tag, ARXIV_LIMIT, caller="structural_arxiv")})
        return tasks

    # ----- step 3b: tag_selection_agent (data-driven: tags of datasets already found) -----
    async def tag_selection_agent(self, query, seeds):
        counts = Counter()
        tag_seeds = {}
        for sid in seeds:
            for t in self.kg.nodes[sid].tags:
                if t.startswith("task_categories:") or ":" not in t:
                    counts[t] += 1
                    tag_seeds.setdefault(t, []).append(sid)
        pool = [t for t, _ in counts.most_common(40)]
        if not pool:
            return []
        data = await self.llm.json_call(
            TAG_SYSTEM,
            f'Query: {query}\nSelect at most {TAGS_TO_SELECT} tags.\nTags: {", ".join(pool)}',
            tag="tag_selection")
        chosen = [t for t in (data.get("tags", []) if isinstance(data, dict) else [])
                  if t in pool][:TAGS_TO_SELECT]
        tasks = []
        for tag in chosen:
            src_ids = tag_seeds[tag]
            usages = set().union(*[seeds[s] for s in src_ids])
            tasks.append({"src": self.kg.nodes[src_ids[0]], "relation": RelationType.SHARES_TAG,
                          "usages": usages,
                          "coro": self.hf_filter(tag, TAG_LIMIT, caller="tag_selection_agent")})
        return tasks

    # ----- step 3c: tag_matching_agent (fixed placeholder vocabulary, per usage) -----
    async def tag_matching_agent(self, query, usage):
        data = await self.llm.json_call(
            TAG_MATCH_SYSTEM,
            f"Query: {query}\nUsage: {usage}\nTags: {', '.join(PLACEHOLDER_TAGS)}",
            tag="tag_matching")
        tags = data.get("tags", []) if isinstance(data, dict) else []
        return [t for t in tags if t in PLACEHOLDER_TAGS][:TAG_MATCH_TO_SELECT]

    async def _tag_match_expand(self, query, usage):
        tags = await self.tag_matching_agent(query, usage)
        if not tags:
            return
        recs_list = await asyncio.gather(
            *[self.hf_filter(t, TAG_LIMIT, caller="tag_matching_agent") for t in tags])
        for recs in recs_list:
            for rec in recs or []:
                self.add_dataset(rec, [usage])

    # ----- step 3d: semantic_paper_search_agent (real tool-calling for the search step) -----
    async def semantic_paper_search_agent(self, query, usage):
        """The model decides the hf_fs search over hf://papers (real tool-calling, restored
        to match the original design -- verified to work well even for natural-language,
        non-keyword queries; see the paraphrase test results). The requested --limit is
        forced to PAPER_SEARCH_LIMIT (120, HF's own ceiling) regardless of what the model
        asked for: only ~25% of papers have any linked dataset at all (verified via a real
        /api/papers/search + /api/datasets?filter=arxiv:<id> test), so under-requesting here
        would often starve this agent for no good reason. The model still decides the query
        text and whether to search at all -- only this one operational constant is enforced.

        Linked datasets are found via HfApi list_datasets(filter="arxiv:<id>") -- the SAME
        verified mechanism the structural (arxiv-tag) expansion agent already uses, and it
        also returns full metadata directly, so no separate validation call is needed. This
        replaces an earlier version that used hf_fs `ls hf://papers/<id>` to guess at linked
        resources -- that format was never confirmed; this one is (and needs no MCP call for
        this part at all, just the regular HfApi search already used elsewhere)."""
        if not self.paper_tools:  # MCP unavailable -- see extra.mcp_error
            return
        calls = await self.llm.tool_call(
            PAPER_SEARCH_SYSTEM,
            f"Research query: {query}\nUsage: {usage}\n{USAGE_DEFINITIONS}",
            tools=self.paper_tools, tag="semantic_paper_search")
        calls = [_force_paper_search_limit(c) for c in calls]
        _datasets, papers = await self.execute_tool_calls(
            calls, caller="semantic_paper_search_agent.search", want="papers")
        if not papers:
            return

        recs_per_paper = await asyncio.gather(*[
            self.hf_filter(f"arxiv:{p['id']}", ARXIV_LIMIT,
                           caller="semantic_paper_search_agent.arxiv_filter")
            for p in papers])

        for p, recs in zip(papers, recs_per_paper):
            if not recs:
                continue
            paper = self.kg.add_node(KnowledgeNode(
                p["id"], NodeType.PAPER,
                metadata={"source": "hf_fs_search", "title": p.get("title", ""),
                          "summary": p.get("summary", ""), "web": p.get("web", "")},
                usages={usage}))
            for rec in recs:
                node = self.add_dataset(rec, [usage])
                self.kg.add_edge(paper, node, RelationType.HAS_DATASET)

    # ----- step 3: orchestrate expansion (gated per Settings — see ablation ladder) -----
    async def expand(self, query, usages, settings: Settings):
        seeds = {}  # id -> usages
        for usage, order in self.usage_hits.items():
            for i in order[:SEED_COUNT]:
                seeds.setdefault(i, set()).add(usage)

        tasks = []
        if seeds and settings.structural:
            tasks += self._arxiv_link_tasks(seeds)
        if seeds and settings.tag_selection:
            tasks += await self.tag_selection_agent(query, seeds)
        if tasks:
            results = await asyncio.gather(*[t["coro"] for t in tasks])
            new_nodes = 0
            for t, recs in zip(tasks, results):
                for rec in recs or []:
                    if rec["id"] not in self.kg.nodes:
                        if new_nodes >= MAX_EXPANSION_NODES:
                            continue
                        new_nodes += 1
                    node = self.add_dataset(rec, t["usages"])
                    if node.id != t["src"].id:
                        self.kg.add_edge(t["src"], node, t["relation"])

        def count_for(usage):
            return sum(1 for n in self.kg.by_type(NodeType.DATASET) if usage in n.usages)

        # tier 1: semantic paper search -- "always" (s2) or "fallback" (s2b, s3), never both
        if settings.paper_search == "always":
            target = list(usages)
        elif settings.paper_search == "fallback":
            target = [u for u in usages if count_for(u) < MIN_DATASETS_PER_USAGE]
        else:
            target = []
        if target:
            await asyncio.gather(*[self.semantic_paper_search_agent(query, u) for u in target])

        # tier 2: tag_matching_agent -- fallback only, by design (s3). Recomputed after tier 1
        # so the cascade is genuine: a usage that paper search already fixed is left alone.
        if settings.tag_matching_fallback:
            target = [u for u in usages if count_for(u) < MIN_DATASETS_PER_USAGE]
            if target:
                await asyncio.gather(*[self._tag_match_expand(query, u) for u in target])

    # ----- step 4: judgement -----
    async def _prefilter(self, query, usage, cands):
        async def batch(chunk):
            lines = [f"- {c.id} | tags: {', '.join(sorted(c.tags)[:10])} | "
                     f"{c.metadata.get('description', '')}" for c in chunk]
            data = await self.llm.json_call(
                JUDGE_SYSTEM,
                f"Query: {query}\nUsage to judge: {usage}\n{USAGE_DEFINITIONS}\n"
                "Candidates:\n" + "\n".join(lines), tag="prefilter")
            return _conf_dict(data, {c.id for c in chunk})

        chunks = [cands[i:i + JUDGE_BATCH] for i in range(0, len(cands), JUDGE_BATCH)]
        conf = {}
        for part in await asyncio.gather(*[batch(c) for c in chunks]):
            conf.update({k: v for k, v in part.items() if v >= KEEP_CONF})
        return conf

    async def _details(self, ds_id):
        if ds_id not in self.details_cache:
            text = await self.mcp_call("hub_repo_details", {
                "repo_ids": [ds_id], "repo_type": "dataset", "include_readme": True},
                caller="deep_judge.details")
            self.details_cache[ds_id] = (text or "")[:DETAIL_CHARS]
        return self.details_cache[ds_id]

    async def _deep_judge(self, query, usage, conf):
        border = sorted([(i, c) for i, c in conf.items() if c < SURE_CONF],
                        key=lambda x: x[1], reverse=True)[:MAX_DEEP]
        if not border:
            return conf
        details = await asyncio.gather(*[self._details(i) for i, _ in border])
        blocks = [f"### {i}\n{d}" for (i, _), d in zip(border, details) if d]
        if not blocks:
            return conf  # no details available -> keep pre-filter confidence
        data = await self.llm.json_call(
            DEEP_SYSTEM,
            f"Query: {query}\nUsage to judge: {usage}\n{USAGE_DEFINITIONS}\n"
            "Candidates:\n" + "\n\n".join(blocks), tag="deep_judge")
        judged_ids = {i for (i, _), d in zip(border, details) if d}
        rejudged = _conf_dict(data, judged_ids)
        out = dict(conf)
        for i in judged_ids:
            if i in rejudged:
                out[i] = rejudged[i]
            else:
                out.pop(i, None)  # deep judge said not relevant (or omitted it)
        return out

    async def judge_all(self, query, usages, settings: Settings):
        datasets = self.kg.by_type(NodeType.DATASET)

        async def one(usage):
            hit_ids = self.usage_hits.get(usage, [])
            hits = [self.kg.nodes[i] for i in hit_ids]
            rest = sorted((n for n in datasets if usage in n.usages and n.id not in set(hit_ids)),
                          key=lambda n: n.metadata.get("downloads", 0), reverse=True)
            cands = (hits + rest)[:MAX_CANDIDATES]  # same pool size regardless of settings.judge,
                                                     # so this stays a single-variable ablation
            if not cands:
                return {}
            if not settings.judge:
                return {c.id: NO_JUDGE_CONFIDENCE for c in cands}
            conf = await self._prefilter(query, usage, cands)
            return await self._deep_judge(query, usage, conf)

        return dict(zip(usages, await asyncio.gather(*[one(u) for u in usages])))

    # ----- step 5: ranking + output -----
    def rank_and_format(self, judged):
        recs = [n.metadata for n in self.kg.by_type(NodeType.DATASET)]
        max_dl = max((r.get("downloads", 0) for r in recs), default=0)
        max_likes = max((r.get("likes", 0) for r in recs), default=0)
        groups = []
        for usage, conf in judged.items():
            scored = []
            for ds_id, c in conf.items():
                if c < MIN_CONFIDENCE:
                    continue
                r = self.kg.nodes[ds_id].metadata
                s = (W_SEM * c + W_AUTH * authority(r, max_dl, max_likes)
                     + W_REC * recency(r.get("updatedAt")))
                scored.append((s, ds_id))
            scored.sort(reverse=True)
            groups.append({"usage": usage, "datasets": [i for _, i in scored[:TOP_K]]})
        return {"usage_groups": groups}

    # ----- orchestration -----
    async def run(self, query, settings: Settings):
        usages = [u for u in detect_usages_deterministic(query) if u in USAGES]
        usage_source = "deterministic" if usages else "default"
        if not usages:  # no usage block found at all -> fixed default, still no LLM call
            usages = list(DEFAULT_USAGES)

        await self.retrieve(query, usages)
        await self.expand(query, usages, settings)
        judged = await self.judge_all(query, usages, settings)
        return self.rank_and_format(judged), usages, usage_source


async def run_agent_kg(query, model, api_base=None, max_turns=None, gen_kwargs=None,
                       setting=DEFAULT_SETTING, tool_cache=None, cache_path=None):
    """Drop-in replacement for run_agent(); returns (final_answer_json_str, metrics).
    `setting` selects a row of the ablation ladder from SETTINGS (default: full cascade).

    Infrastructure failures are NOT swallowed any more: a failed MCP connection, a tool /
    Hub call that keeps failing (ToolInfraError) or an LLM server error that persists
    (LLMInfraError) propagate to the caller, which redoes the sample. Before, a failed MCP
    connection silently ran the whole pipeline without tools and stored an empty result."""
    if setting not in SETTINGS:
        raise ValueError(f"Unknown setting {setting!r}; choose one of {sorted(SETTINGS)}")
    settings = SETTINGS[setting]

    llm = LLM(model, api_base, gen_kwargs)
    conn = McpConnection(hf_token())
    await conn.connect()                       # failure -> exception -> sample is redone
    try:
        tools = (await conn.session.list_tools()).tools
        tool_props = {t.name: set(tool_schema(t).get("properties", {})) for t in tools}
        by_name = {t.name: mcp_tool_to_openai_schema(t) for t in tools}
        # tool subsets per step -- matches the original app's per-agent tool scoping:
        # query_understanding_agent could use either dataset-search tool; the paper-search
        # agent only ever used the papers-search tool (paper_search there, hf_fs here)
        retrieval_tools = [by_name[n] for n in ("hub_repo_search", "hf_fs") if n in by_name]
        paper_tools = [by_name[n] for n in ("hf_fs",) if n in by_name]
        if not retrieval_tools:
            raise ToolInfraError(f"MCP server offers none of the retrieval tools: {sorted(by_name)}")

        agent = KGAgent(llm, conn, tool_props, retrieval_tools=retrieval_tools,
                        paper_tools=paper_tools, tool_cache=tool_cache, cache_path=cache_path)
        answer, usages, usage_source = await agent.run(query, settings)
    finally:
        await conn.close()
    mcp_error = None

    metrics = {
        "n_tool_calls": len(agent.log),
        "n_tool_errors": sum(1 for t in agent.log if t.get("error")),
        "n_tool_model_errors": agent.n_tool_model_errors,
        "n_tool_infra_retries": agent.n_tool_infra_retries,
        "n_hf_infra_retries": agent.n_hf_infra_retries,
        "n_turns_used": len(llm.usage),   # = number of LLM calls for this system
        "n_llm_calls": len(llm.usage),
        "max_turns": max_turns,
        "budget_exhausted": False,
        "finish_reasons": llm.finish_reasons,
        "output_truncated": "length" in llm.finish_reasons,
        "tool_calls_log": agent.log,
        "prompt_tokens": sum_tokens(llm.usage, "prompt_tokens"),
        "completion_tokens": sum_tokens(llm.usage, "completion_tokens"),
        "total_tokens": sum_tokens(llm.usage, "total_tokens"),
        "extra": {
            "setting": setting,
            "kg": agent.kg.stats(),
            "usages": usages,
            "usage_source": usage_source,  # "deterministic" (parsed the append_usage block,
                                           # no LLM call) or "default" (block absent -> fixed
                                           # pair, still no LLM call)
            "llm_calls_log": llm.calls,  # per-call: tag, ok, finish_reason, usage, result/tool_calls
            "llm_calls_by_tag": dict(Counter(c["tag"] for c in llm.calls)),
            "tool_calls_by_caller": dict(Counter(t.get("caller") for t in agent.log)),
            "mcp_error": mcp_error,
            "llm_errors": llm.errors,
        },
    }
    return json.dumps(answer, ensure_ascii=False), metrics
