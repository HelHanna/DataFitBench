"""
Benchmark evaluation, step 01: run a retrieval system on the benchmark queries.

Two systems can be run on the same benchmark file:
  --system baseline   agentic baseline: the LLM gets the tools of the Hugging Face MCP
                      server and searches in a loop until it returns its answer
  --system kg         DatasetChat (datasetchat/datasetchat_agent.py); --setting selects
                      the ablation level (s0, s0_nj, ..., s3, s3_nj)

The model is served by vLLM (or Ollama / OpenAI / Anthropic via LiteLLM). For every
benchmark query, one JSON line with the returned usage groups and detailed logs
(tool calls, tokens, finish reasons, failure reason) is written to
<out-dir>/<provider>_<model>_<run-tag>_<setting/factors>.jsonl, plus a .config.json and
a .summary.json per run.

Infrastructure errors (network, Hub, MCP server, vLLM restarts) are retried and never
counted against the model: a sample that still fails is computed again on the next start.

Usage
  python 01_run_retrieval.py --provider vllm --model Qwen/Qwen2.5-7B-Instruct \\
      --api-base http://localhost:8000/v1 --benchmark benchmark_subset.jsonl \\
      --temperature 0 --max-model-len 32768 --fixed-search-limit 10 --out-dir v4
  python 01_run_retrieval.py --system kg --setting s3 ... --out-dir v4_kg
"""
import asyncio
import collections
import contextlib
import json
import os
import re
import sys
import time
import argparse
import datetime
import traceback
from importlib.metadata import version as pkg_version

import litellm

# Shared infrastructure (HF token, MCP session, retries) -- identical for the baseline and
# DatasetChat, so that network / Hub / server errors are handled the same for both systems.
from common import (HF_MCP_URL, TOOL_TIMEOUT_S, TOOL_RETRY_BACKOFF_S, INFRA_TEXT_RE,
                    ToolInfraError, LLMInfraError, hf_token, open_mcp_session, McpConnection,
                    flatten_exceptions, is_transport_exception, result_is_error, result_text,
                    is_empty_result, call_tool_robust as _call_tool_robust, acompletion_robust,
                    extract_json)

from pathlib import Path
from tqdm import tqdm


# ============================
# Configuration (defaults, everything can be overridden via the CLI)
# ============================

DEFAULT_MAX_TURNS = 20            # safety net only, should rarely apply
DEFAULT_MAX_OUTPUT_TOKENS = 4096  # per call, identical for all models and context windows
LLM_TIMEOUT_S = 900               # do not wait forever for hanging requests

# ---- infrastructure errors are NEVER counted against the model (retry logic: common.py) ----
MAX_INFRA_RETRIES = 3                     # redo the whole sample if an infra error remains
SAMPLE_RETRY_BACKOFF_S = 30
MAX_CONSECUTIVE_INFRA_FAILURES = 5        # then stop the run (exit 3) instead of producing garbage

# ---- Tool-Schleifen ----
LOOP_REPEAT_THRESHOLD = 3   # identischer Call (Name + Argumente) >= 3x im Sample = Schleife

SYSTEM_PROMPT = """You are a dataset retrieval assistant.
You have access to the Hugging Face MCP tools to search for suitable datasets.
A user query might search for different dataset usages, e.g. training, evaluation or source datasets.
The usages are defined as follows:
- source
  An existing dataset or data source that is used as input to create, filter, or curate another dataset introduced in this paper.
  The dataset is not directly used for model training or evaluation, but serves as source material.

- pretraining
  The dataset is used for language model pretraining or continual pretraining before downstream supervised training or fine-tuning.

- training
  The dataset is used for supervised or self-supervised model training.
  Do not use this category for language model pretraining or fine-tuning.

- fine_tuning
  The dataset is used to adapt an already pretrained model using supervised fine-tuning (SFT), instruction tuning, preference tuning, or similar post-pretraining training.

- evaluation
  The dataset is used to evaluate, test, benchmark, or compare model performance.
  Use this category for all evaluation datasets, including benchmark datasets.

- ablation
  The dataset is used in an ablation study or controlled experiment to analyze the effect of individual components, design choices, or training strategies.
  Assign this usage only if the paper explicitly identifies the experiment as an ablation study or performs controlled analyses on this dataset.


TASK:
1. Identify which useages are needed based on the query
2. Use the tools to identify suitable Hugging Face Datasets for each use case
3. Provide a JSON with the following format:

{ "usage_groups": [
    {
        "usage": "",
        "datasets": [
            "organisation/name"
        ]
    },
    {
        "usage": "",
        "datasets": [
            "organisation/name"
        ]
    }
  ]
}


Do not include any reasoning, just output JSON.
If you are unable to use a tool, provide an empty array and use the field "reasoning" to state why tool usage was not available to you.
"""

CLOSING_PROMPT = (
    "Now only return the final JSON based on the results so far. "
    "No further tool calls."
)

MASK_PREFIX = "[Older tool output removed to fit the context window."


# ============================
# Benchmark / Ausgabe
# ============================

def load_benchmark(path):
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def is_infra_record(obj):
    err = obj.get("error") or {}
    return isinstance(err, dict) and err.get("category") == "infra"


def compact_output_file(output_file):
    """Removes infra-error entries from the result file, so that in the end there is exactly
    ONE valid entry per sample (infra samples are computed again)."""
    output_file = Path(output_file)
    if not output_file.exists():
        return 0
    keep, dropped = [], 0
    with output_file.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
            except Exception:
                dropped += 1          # abgebrochene letzte Zeile
                continue
            if is_infra_record(obj):
                dropped += 1
                continue
            keep.append(line.rstrip("\n"))
    if dropped:
        tmp = output_file.with_suffix(".tmp")
        tmp.write_text("\n".join(keep) + ("\n" if keep else ""), encoding="utf-8")
        tmp.replace(output_file)
    return dropped


def load_processed_ids(output_file):
    output_file = Path(output_file)
    if not output_file.exists():
        return set()
    processed = set()
    with output_file.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                processed.add(json.loads(line)["id"])
    return processed


def save_jsonl(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False)
        f.write("\n")


def output_stem(args):
    safe = args.model.replace("/", "_").replace(":", "_")
    temp = "default" if args.temperature is None else f"{args.temperature:g}"
    if args.system == "kg":
        # DatasetChat: no turns, no search limit (both part of the design)
        return (f"{args.provider}_{safe}_{args.run_tag}"
                f"_kg-{args.setting}_temp{temp}_ctx{args.max_model_len}")
    lim = f"lim{args.fixed_search_limit}" if args.fixed_search_limit else "limfree"
    return (
        f"{args.provider}_{safe}_{args.run_tag}"
        f"_turns{args.max_turns}_temp{temp}_ctx{args.max_model_len}_{lim}"
    )


# ============================
# Hilfsfunktionen
# ============================

def build_gen_kwargs(args):
    kwargs = {"max_tokens": args.max_output_tokens, "timeout": LLM_TIMEOUT_S}

    if args.temperature is not None:
        kwargs["temperature"] = args.temperature
        if args.temperature == 0:
            # Make greedy really greedy: explicitly neutralise the defaults from
            # generation_config.json (e.g. repetition_penalty).
            kwargs["top_p"] = 1.0
            kwargs["extra_body"] = {"repetition_penalty": 1.0, "top_k": -1, "min_p": 0.0}

    if args.provider == "vllm":
        kwargs["seed"] = args.seed

    return kwargs


def mcp_tool_to_openai_schema(tool):
    return {
        "type": "function",
        "function": {
            "name": tool.name,
            "description": tool.description or "",
            "parameters": tool.input_schema or {"type": "object", "properties": {}},
        },
    }


def usage_to_dict(usage):
    if usage is None:
        return None
    return {
        "prompt_tokens": getattr(usage, "prompt_tokens", None),
        "completion_tokens": getattr(usage, "completion_tokens", None),
        "total_tokens": getattr(usage, "total_tokens", None),
    }


def sum_tokens(usage_list, key):
    vals = [u[key] for u in usage_list if u and u.get(key) is not None]
    return sum(vals) if vals else None


def assistant_to_dict(msg):
    """Only role/content/tool_calls go back into the history. Reasoning text is NOT
    sent back (it would otherwise fill the context of reasoning models)."""
    d = {"role": "assistant", "content": msg.content}
    if msg.tool_calls:
        d["tool_calls"] = [
            {
                "id": tc.id,
                "type": "function",
                "function": {"name": tc.function.name, "arguments": tc.function.arguments},
            }
            for tc in msg.tool_calls
        ]
    return d


def context_chars(messages):
    total = 0
    for m in messages:
        total += len(m.get("content") or "")
        for tc in m.get("tool_calls") or []:
            total += len(tc["function"]["name"]) + len(tc["function"]["arguments"] or "")
    return total


# ---- Kontext-Management: alte Tool-Ergebnisse auf Repo-IDs reduzieren ----

ID_RE = re.compile(r"\b([A-Za-z0-9][\w.\-]*/[A-Za-z0-9][\w.\-]*)\b")
ID_SKIP = ("http", "huggingface.co", "hf.co", "datasets/", "models/", "spaces/")


def stub_for(text):
    # Heuristic! Check with output_preview in the log that the IDs are recognised correctly.
    ids = []
    for m in ID_RE.findall(text or ""):
        if m.lower().startswith(ID_SKIP) or m in ids:
            continue
        ids.append(m)
    return f"{MASK_PREFIX} Repo IDs it contained: {', '.join(ids[:40]) or 'none'}]"


def mask_oldest_observation(messages):
    for m in messages:
        if m.get("role") == "tool" and not (m.get("content") or "").startswith(MASK_PREFIX):
            m["content"] = stub_for(m["content"])
            return True
    return False


def is_context_error(e):
    if isinstance(e, litellm.ContextWindowExceededError):
        return True
    text = str(e).lower()
    return isinstance(e, litellm.BadRequestError) and (
        "context length" in text or "maximum context" in text or "too long" in text
    )


# ---- errors: unpack ExceptionGroups and classify them ----

def classify_exception(e, stage):
    """category: infra  = server / network / MCP (retried, never counted against the model)
                 budget = context full
                 model  = the model produced something invalid
                 unknown"""
    if isinstance(e, ToolInfraError):
        return "mcp_tool_infra", "infra"
    if isinstance(e, LLMInfraError):
        return "llm_server_error", "infra"
    if is_context_error(e):
        return "context_overflow", "budget"
    if isinstance(e, (litellm.Timeout, litellm.APIConnectionError, litellm.RateLimitError,
                      litellm.ServiceUnavailableError, litellm.InternalServerError)):
        return "llm_server_error", "infra"
    if isinstance(e, litellm.BadRequestError):
        # z.B. kaputte Tool-Call-Nachricht, die das Chat-Template ablehnt
        return "llm_bad_request", "model"
    if stage.startswith("mcp") or is_transport_exception(e):
        return "mcp_error", "infra"
    if type(e).__name__ == "MCPError" and INFRA_TEXT_RE.search(str(e)):
        return "mcp_error", "infra"
    return type(e).__name__, "unknown"


def describe_error(e, stage):
    leaves = flatten_exceptions(e)
    # most important cause first: ToolInfraError > infra > rest
    def rank(x):
        t, c = classify_exception(x, stage)
        return 0 if isinstance(x, ToolInfraError) else (1 if c == "infra" else 2)
    leaves_sorted = sorted(leaves, key=rank) if leaves else [e]
    root = leaves_sorted[0]
    err_type, category = classify_exception(root, stage)
    return {
        "stage": stage,  # where exactly it happened
        "type": err_type,
        "category": category,
        "exception": type(root).__name__,
        "message": str(root)[:2000],
        "all_exceptions": [f"{type(x).__name__}: {str(x)[:300]}" for x in leaves],
        "traceback": "".join(
            traceback.format_exception(type(root), root, root.__traceback__)
        )[-4000:],
    }


async def call_tool_robust(conn, name, arguments, entry):
    """Baseline variant: like common.call_tool_robust, result as a JSON list (format of the
    tool cache and of the earlier baseline runs)."""
    kind, texts = await _call_tool_robust(conn, name, arguments, entry, allow_reconnect=True)
    if kind == "model_error":
        return kind, texts[0]
    return kind, json.dumps(texts, ensure_ascii=False)


# ============================
# Text analysis of the final answer (loops, unparsed tool calls)
# ============================

TOOL_MARKERS = ("<tool_call>", "[TOOL_CALLS]", "<|python_tag|>", "to=functions.",
                "<|tool_call|>", "<start_function_call>", "<|tool_calls_section_begin|>")


def analyze_text(text, tool_names):
    """Detects tool calls that arrived as text instead of a structured call (the parser
    failed, mostly because the output was truncated), repetitions among them (tool loop)
    and degenerate repetitions in general."""
    info = {"unparsed_tool_calls": False, "n_text_tool_calls": 0,
            "max_text_call_repeats": 0, "repetition": False}
    if not text:
        return info
    names = "|".join(re.escape(n) for n in tool_names) or r"\w+"
    name_hits = re.findall(rf'"name"\s*:\s*"(?:{names})"', text)
    if any(m in text for m in TOOL_MARKERS) or name_hits:
        info["unparsed_tool_calls"] = True
    calls = re.findall(
        rf'\{{\s*"name"\s*:\s*"(?:{names})"\s*,\s*"(?:arguments|parameters)"\s*:\s*\{{.*?\}}\s*\}}',
        text, re.DOTALL)
    info["n_text_tool_calls"] = max(len(calls), len(name_hits))
    if calls:
        counts = collections.Counter(re.sub(r"\s+", "", c) for c in calls)
        info["max_text_call_repeats"] = max(counts.values())
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    if len(lines) >= 20:
        top = collections.Counter(lines).most_common(1)[0][1]
        if top >= 20 and top >= 0.5 * len(lines):
            info["repetition"] = True
    return info


# order = priority for "failure_reason"
FAILURE_PRIORITY = [
    "infra_error",          # should not occur after the retries (computed again)
    "error",                # other abort
    "tool_loop",            # identical call >= LOOP_REPEAT_THRESHOLD (structured or as text)
    "unparsed_tool_calls",  # tool calls as text in the answer (mostly truncated)
    "repetition",           # degenerate repetition in the answer
    "context_overflow",
    "budget_exhausted",
    "empty_response",
    "no_json",
    "invalid_json",
    "invalid_schema",       # JSON without valid "usage_groups"
    "truncated",            # some call with finish_reason=length
]


def determine_outcome(state, error, parsed, text_info):
    flags = []
    if error is not None:
        flags.append("infra_error" if error["category"] == "infra" else "error")
    if state["loop_detected"] or text_info["max_text_call_repeats"] >= LOOP_REPEAT_THRESHOLD:
        flags.append("tool_loop")
    if text_info["unparsed_tool_calls"]:
        flags.append("unparsed_tool_calls")
    if text_info["repetition"]:
        flags.append("repetition")
    if state["status"] in ("context_overflow", "budget_exhausted"):
        flags.append(state["status"])
    if isinstance(parsed, dict) and "error" in parsed and "raw" in parsed:
        flags.append({"empty response": "empty_response", "no json": "no_json"}
                     .get(parsed["error"], "invalid_json"))
    elif not (isinstance(parsed, dict) and isinstance(parsed.get("usage_groups"), list)):
        flags.append("invalid_schema")
    if "length" in state["finish_reasons"]:
        flags.append("truncated")

    failure = next((f for f in FAILURE_PRIORITY if f in flags), "none")
    # informative only (NOT failure reasons, this is model behaviour):
    if state["n_tool_calls"] == 0:
        flags.append("no_tool_use")
    if state["n_results_nonempty"] == 0:
        flags.append("no_search_results")
    return failure, flags


# ============================
# MCP Agent
# ============================

def new_state(max_turns):
    """Lives OUTSIDE run_agent -> survives a crash."""
    return {
        "stage": "init",
        "status": None,  # ok | budget_exhausted | context_overflow | tool_loop | error
        "final_answer": None,
        "n_turns_used": 0,
        "max_turns": max_turns,
        "n_tool_calls": 0,
        "n_tool_model_errors": 0,     # tool errors caused by the model (passed to the model)
        "n_tool_infra_retries": 0,    # transparently retried infra errors (not passed to the model)
        "n_mcp_reconnects": 0,
        "n_results_nonempty": 0,
        "n_results_empty": 0,
        "loop_detected": False,
        "max_identical_calls": 0,
        "tool_names": [],
        "tool_calls_log": [],
        "usage_per_call": [],
        "finish_reasons": [],
        "n_masked_observations": 0,
        "context_chars_per_call": [],
        "trajectory": [],  # assistant messages incl. reasoning, for the error analysis
    }


async def llm_call(state, messages, model, api_base, gen_kwargs, **extra):
    """LLM call with context management. Returns None if the context is still too small
    after masking all old tool results."""
    while True:
        state["context_chars_per_call"].append(context_chars(messages))
        try:
            response = await acompletion_robust(
                model=model, api_base=api_base, messages=messages, **extra, **gen_kwargs
            )
        except Exception as e:
            if not is_context_error(e):
                raise
            if mask_oldest_observation(messages):
                state["n_masked_observations"] += 1
                continue
            return None

        state["usage_per_call"].append(usage_to_dict(getattr(response, "usage", None)))
        state["finish_reasons"].append(response.choices[0].finish_reason)
        msg = response.choices[0].message
        state["trajectory"].append({
            "stage": state["stage"],
            "content": msg.content,
            "reasoning": getattr(msg, "reasoning_content", None),
            "tool_calls": [
                {"name": tc.function.name, "arguments": tc.function.arguments}
                for tc in (msg.tool_calls or [])
            ],
            "finish_reason": response.choices[0].finish_reason,
        })
        return response


async def run_agent(state, query, model, api_base, max_turns, gen_kwargs, args, tool_cache):

    state["stage"] = "mcp_connect"
    conn = McpConnection(hf_token())
    await conn.connect()
    try:
        state["stage"] = "mcp_list_tools"
        mcp_tools = (await conn.session.list_tools()).tools
        openai_tools = [mcp_tool_to_openai_schema(t) for t in mcp_tools]
        state["tool_names"] = [t.name for t in mcp_tools]
        tool_params = {
            t.name: set(((t.input_schema or {}).get("properties") or {}).keys())
            for t in mcp_tools
        }

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": query},
        ]
        call_counts = collections.Counter()   # for the loop detection
        memo = {}                             # results within this sample

        for turn in range(max_turns):
            state["n_turns_used"] = turn + 1
            state["stage"] = f"llm_turn_{turn + 1}"

            response = await llm_call(
                state, messages, model, api_base, gen_kwargs,
                tools=openai_tools, tool_choice="auto",
            )
            if response is None:
                state["status"] = "context_overflow"
                break

            msg = response.choices[0].message
            messages.append(assistant_to_dict(msg))

            if not msg.tool_calls:
                state["final_answer"] = msg.content
                state["status"] = "ok"
                break

            for tool_call in msg.tool_calls:
                name = tool_call.function.name
                state["n_tool_calls"] += 1
                state["stage"] = f"tool_turn_{turn + 1}_{name}"
                entry = {"turn": turn + 1, "name": name, "arguments": None,
                         "requested_limit": None, "error": None, "error_kind": None,
                         "empty_result": None, "output_chars": None, "output_preview": None,
                         "cached": False, "infra_retries": 0, "infra_errors": []}
                state["tool_calls_log"].append(entry)

                try:
                    arguments = json.loads(tool_call.function.arguments or "{}")
                    if not isinstance(arguments, dict):
                        raise json.JSONDecodeError("arguments are not a JSON object",
                                                   tool_call.function.arguments or "", 0)
                except json.JSONDecodeError as e:
                    entry["error"] = f"invalid_arguments_json: {str(e)[:200]}"
                    entry["error_kind"] = "model"
                    state["n_tool_model_errors"] += 1
                    tool_output = f"Error: tool arguments are not valid JSON ({e})"
                    call_counts[json.dumps([name, tool_call.function.arguments])] += 1
                else:
                    # what the model itself asked for (also logged in fixed mode)
                    entry["requested_limit"] = arguments.get("limit")
                    # same result size for all models
                    if args.fixed_search_limit and "limit" in tool_params.get(name, set()):
                        arguments["limit"] = args.fixed_search_limit
                    entry["arguments"] = arguments

                    key = json.dumps([name, arguments], sort_keys=True)
                    call_counts[key] += 1

                    if key in memo:
                        kind, tool_output = memo[key]
                        entry["cached"] = True
                    elif tool_cache is not None and key in tool_cache:
                        kind, tool_output = "ok", tool_cache[key]
                        entry["cached"] = True
                    else:
                        # infra error -> retried in here; persistent -> ToolInfraError
                        kind, tool_output = await call_tool_robust(conn, name, arguments, entry)
                        state["n_tool_infra_retries"] += entry["infra_retries"]
                        if kind == "ok" and tool_cache is not None:
                            tool_cache[key] = tool_output
                            save_jsonl(args.tool_cache, {"key": key, "output": tool_output})
                    memo[key] = (kind, tool_output)

                    if kind == "model_error":
                        entry["error"] = tool_output[:300]
                        entry["error_kind"] = "model"
                        state["n_tool_model_errors"] += 1
                        tool_output = f"Error: {tool_output}"
                    else:
                        entry["empty_result"] = is_empty_result(tool_output)
                        if entry["empty_result"]:
                            state["n_results_empty"] += 1
                        else:
                            state["n_results_nonempty"] += 1

                    if args.max_tool_output_chars and len(tool_output) > args.max_tool_output_chars:
                        tool_output = tool_output[:args.max_tool_output_chars] + " ...[truncated]"

                entry["output_chars"] = len(tool_output)
                entry["output_preview"] = tool_output[:300]
                messages.append({"role": "tool", "tool_call_id": tool_call.id,
                                 "content": tool_output})

            # ---- Tool-Schleife? -> abbrechen, Abschlussantwort erzwingen ----
            state["max_identical_calls"] = max(call_counts.values()) if call_counts else 0
            if state["max_identical_calls"] >= LOOP_REPEAT_THRESHOLD:
                state["loop_detected"] = True
                state["status"] = "tool_loop"
                break

        state["n_mcp_reconnects"] = conn.n_reconnects

        # ---- forced final answer (turn limit, loop or context full) ----
        if state["final_answer"] is None:
            if state["status"] is None:
                state["status"] = "budget_exhausted"
            if state["status"] == "context_overflow":
                while mask_oldest_observation(messages):
                    state["n_masked_observations"] += 1

            state["stage"] = "closing_call"
            closing = messages + [{"role": "user", "content": CLOSING_PROMPT}]
            response = await llm_call(
                state, closing, model, api_base, gen_kwargs,
                tools=openai_tools, tool_choice="none",
            )
            if response is not None:
                state["final_answer"] = response.choices[0].message.content

        state["stage"] = "done"
    finally:
        await conn.close()


# ============================
# DatasetChat (--system kg)
# ============================

TOOL_CALLING_TAGS = ("query_understanding", "semantic_paper_search")


async def run_kg(state, query, model, api_base, gen_kwargs, args, tool_cache):
    """Runs the DatasetChat pipeline. Infrastructure errors (MCP connection, tool / Hub calls,
    vLLM) are retried in common.py / datasetchat_agent.py; if they persist, they arrive here
    as an exception -> the main loop computes the sample again (never scored)."""
    from datasetchat.datasetchat_agent import run_agent_kg

    state["stage"] = "kg_pipeline"
    answer, m = await run_agent_kg(query, model, api_base=api_base, gen_kwargs=gen_kwargs,
                                   setting=args.setting, tool_cache=tool_cache,
                                   cache_path=args.tool_cache)
    extra = m.get("extra") or {}
    calls_log = extra.get("llm_calls_log", [])
    tool_steps = [c for c in calls_log if c.get("tag") in TOOL_CALLING_TAGS]

    state["final_answer"] = answer
    state["status"] = "ok"
    # tool calls decided by the MODEL (for no_tool_use), not the Python calls
    state["n_tool_calls"] = sum(c.get("n_tool_calls", 0) for c in tool_steps)
    state["n_tool_model_errors"] = m.get("n_tool_model_errors", 0)
    state["n_tool_infra_retries"] = m.get("n_tool_infra_retries", 0) + m.get("n_hf_infra_retries", 0)
    state["n_results_nonempty"] = (extra.get("kg") or {}).get("datasets", 0)
    state["tool_calls_log"] = m["tool_calls_log"]
    state["finish_reasons"] = m["finish_reasons"]
    state["n_turns_used"] = m.get("n_llm_calls")
    state["trajectory"] = calls_log
    state["kg_extra"] = {k: v for k, v in extra.items() if k != "llm_calls_log"}
    state["kg_extra"]["n_mcp_calls_total"] = m["n_tool_calls"]
    state["kg_tokens"] = {k: m.get(k) for k in ("prompt_tokens", "completion_tokens", "total_tokens")}
    state["kg_tool_steps"] = tool_steps
    state["stage"] = "done"


def kg_text_info(state):
    """Tool calls as text instead of structured calls (parser problem / truncated) in the two
    tool-calling steps of DatasetChat."""
    info = {"unparsed_tool_calls": False, "n_text_tool_calls": 0,
            "max_text_call_repeats": 0, "repetition": False}
    for c in state.get("kg_tool_steps", []):
        if c.get("n_tool_calls"):
            continue
        sub = analyze_text(c.get("content_preview") or "", state.get("tool_names") or
                           ["hub_repo_search", "hf_fs", "hub_repo_details", "hf_whoami"])
        for k in ("unparsed_tool_calls", "repetition"):
            info[k] = info[k] or sub[k]
        info["n_text_tool_calls"] += sub["n_text_tool_calls"]
        info["max_text_call_repeats"] = max(info["max_text_call_repeats"], sub["max_text_call_repeats"])
    return info


# ============================
# JSON extraction: shared implementation in common.py (baseline and DatasetChat)
# ============================

def build_model_string(provider, model):
    if provider == "ollama":
        return f"ollama/{model}"
    if provider in ("openai", "vllm"):
        return f"openai/{model}"
    if provider == "anthropic":
        return f"anthropic/{model}"
    raise ValueError(f"Unknown provider: {provider}")


# ============================
# CLI
# ============================

def parse_args():
    p = argparse.ArgumentParser(description="Hugging Face MCP Agent with LiteLLM")
    p.add_argument("--provider", default="ollama", choices=["ollama", "openai", "anthropic", "vllm"])
    p.add_argument("--model", default="qwen2.5:0.5b")
    p.add_argument("--api-base", default=None)
    p.add_argument("--benchmark", default="benchmark.jsonl")
    p.add_argument("--max-turns", type=int, default=DEFAULT_MAX_TURNS)
    p.add_argument("--max-output-tokens", type=int, default=DEFAULT_MAX_OUTPUT_TOKENS)
    p.add_argument("--temperature", type=float, default=None,
                   help="omit = model default (generation_config.json), 0 = greedy")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--run-tag", default="main")
    p.add_argument("--max-model-len", type=int, default=None,
                   help="for documentation only: --max-model-len of the vLLM server")
    p.add_argument("--fixed-search-limit", type=int, default=None,
                   help="overrides 'limit' in the tool arguments (same result size)")
    p.add_argument("--max-tool-output-chars", type=int, default=None)
    p.add_argument("--tool-cache", default=None,
                   help="JSONL cache of tool results, shared by all models")
    p.add_argument("--out-dir", default="predictions_final")
    p.add_argument("--max-samples", type=int, default=None,
                   help="only the first N benchmark samples (test runs)")
    p.add_argument("--system", choices=["baseline", "kg"], default="baseline",
                   help="baseline = agentic loop, kg = DatasetChat (datasetchat/datasetchat_agent.py)")
    p.add_argument("--setting", default="s3",
                   help="only for --system kg: ablation level (s0, s0_nj, ..., s3, s3_nj)")
    p.add_argument("--no-preflight", action="store_true",
                   help="skip the MCP / tool-call check at the start (run_benchmark.sh does it itself)")
    p.add_argument("--probe-fail", choices=["abort", "warn"], default="abort",
                   help="if the probe request returns no structured tool call: abort (exit 5) or only warn")
    return p.parse_args()


def load_tool_cache(path):
    """Reads ALL tool_cache_*.jsonl in the same folder (parallel workers each write their own
    file); new entries are written to `path` only."""
    if not path:
        return None
    cache = {}
    files = set(Path(path).parent.glob("tool_cache_*.jsonl")) | {Path(path)}
    for p in sorted(files):
        if not p.exists():
            continue
        with p.open(encoding="utf-8") as f:
            for line in f:
                try:
                    obj = json.loads(line)
                except Exception:
                    continue  # unvollstaendige Zeile ignorieren
                cache.setdefault(obj["key"], obj["output"])
    return cache


def print_run_summary(output_path, n_infra_left):
    rows = []
    with Path(output_path).open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    reasons = collections.Counter(r.get("failure_reason", "?") for r in rows)
    flags = collections.Counter(f for r in rows for f in r.get("flags", []))
    summary = {
        "n_samples": len(rows),
        "failure_reasons": dict(reasons.most_common()),
        "flags": dict(flags.most_common()),
        "tool_calls": sum(r.get("n_tool_calls", 0) for r in rows),
        "tool_model_errors": sum(r.get("n_tool_model_errors", 0) for r in rows),
        "tool_infra_retries": sum(r.get("n_tool_infra_retries", 0) for r in rows),
        "infra_samples_left": n_infra_left,
    }
    Path(str(output_path).replace(".jsonl", ".summary.json")).write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    # one line that run_benchmark.sh copies into the overall summary
    print("RUN SUMMARY: " + json.dumps(summary, ensure_ascii=False))


# ============================
# Start
# ============================

if __name__ == "__main__":

    args = parse_args()
    model = build_model_string(args.provider, args.model)
    stem = output_stem(args)
    output_path = Path(args.out_dir) / f"{stem}.jsonl"
    error_log_path = Path(args.out_dir) / f"{stem}.errors.jsonl"
    gen_kwargs = build_gen_kwargs(args)
    tool_cache = load_tool_cache(args.tool_cache)
    n_dropped = compact_output_file(output_path)
    processed = load_processed_ids(output_path)

    if hf_token() is None:
        print("WARNING: HF_TOKEN is missing or a placeholder -> MCP runs ANONYMOUSLY "
              "(rate limits!).", file=sys.stderr)

    run_config = {
        "system": args.system,
        "setting": args.setting if args.system == "kg" else None,
        "model": args.model,
        "provider": args.provider,
        "run_tag": args.run_tag,
        "max_turns": args.max_turns,
        "max_output_tokens": args.max_output_tokens,
        "temperature": args.temperature,  # None = Modell-Default
        "seed": args.seed,
        "max_model_len": args.max_model_len,
        "fixed_search_limit": args.fixed_search_limit,
        "max_tool_output_chars": args.max_tool_output_chars,
        "tool_cache": args.tool_cache,
        "gen_kwargs": {k: v for k, v in gen_kwargs.items() if k != "timeout"},
        "loop_repeat_threshold": LOOP_REPEAT_THRESHOLD,
        "tool_retry_backoff_s": TOOL_RETRY_BACKOFF_S,
        "max_infra_retries": MAX_INFRA_RETRIES,
        "hf_token_used": hf_token() is not None,
        "litellm_version": pkg_version("litellm"),
        "mcp_version": pkg_version("mcp"),
        "system_prompt_chars": len(SYSTEM_PROMPT),
    }
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    (Path(args.out_dir) / f"{stem}.config.json").write_text(
        json.dumps(run_config, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print(f"Output: {output_path}\nConfig: {json.dumps(run_config, ensure_ascii=False)}\n"
          f"Already processed: {len(processed)} | infra entries removed (computed again): {n_dropped}")

    if args.system == "kg":
        from datasetchat.datasetchat_agent import SETTINGS
        if args.setting not in SETTINGS:
            print(f"ERROR: unknown setting {args.setting!r}, allowed: {sorted(SETTINGS)}")
            sys.exit(2)

    if not args.no_preflight:
        import preflight_checks
        print("========== Preflight: MCP + HF-Token ==========")
        if asyncio.run(preflight_checks.check_mcp()) != 0:
            print("ABORT: MCP preflight failed -> every run would be worthless.")
            sys.exit(1)
        if args.api_base:
            print("========== Preflight: structured tool call ==========")
            rc = asyncio.run(preflight_checks.check_llm(args.api_base, args.model, args.max_output_tokens))
            if rc != 0 and args.probe_fail == "abort":
                print("ABORT: tool-call probe failed (parser/template?). "
                      "Use --probe-fail warn to run anyway.")
                sys.exit(5)

    benchmark = load_benchmark(args.benchmark)
    if args.max_samples:
        benchmark = benchmark[:args.max_samples]

    consecutive_infra = 0
    n_infra_left = 0

    for sample in tqdm(benchmark, total=len(benchmark)):

        if sample["paper_id"] in processed:
            continue

        print("=" * 80)
        print(sample["paper_id"])

        for attempt in range(MAX_INFRA_RETRIES + 1):
            state = new_state(args.max_turns)
            error = None
            started = datetime.datetime.now().isoformat(timespec="seconds")
            try:
                if args.system == "kg":
                    asyncio.run(run_kg(state, sample["query"], model, args.api_base,
                                       gen_kwargs, args, tool_cache))
                else:
                    asyncio.run(run_agent(state, sample["query"], model, args.api_base,
                                          args.max_turns, gen_kwargs, args, tool_cache))
            except KeyboardInterrupt:
                raise
            except BaseException as e:
                error = describe_error(e, state["stage"])
                state["status"] = "error"
                print(f"\n[ERROR] stage={error['stage']} type={error['type']} "
                      f"category={error['category']}\n  {error['message'][:500]}")
                save_jsonl(error_log_path, {"id": sample["paper_id"], "attempt": attempt,
                                            "time": started, **error})

            if error is None or error["category"] != "infra" or attempt == MAX_INFRA_RETRIES:
                break
            wait = SAMPLE_RETRY_BACKOFF_S * (attempt + 1)
            print(f"Infra error -> redo the whole sample, retry {attempt + 1}/{MAX_INFRA_RETRIES} "
                  f"in {wait}s")
            time.sleep(wait)

        result = state["final_answer"]
        parsed = extract_json(result)
        text_info = (kg_text_info(state) if args.system == "kg"
                     else analyze_text(result, state["tool_names"]))
        failure_reason, flags = determine_outcome(state, error, parsed, text_info)

        kg = args.system == "kg"
        save_jsonl(output_path, {
            "id": sample["paper_id"],
            "title": sample["title"],
            "query": sample["query"],
            "provider": args.provider,
            "model": args.model,
            "system": args.system,
            "setting": args.setting if kg else None,
            "started_at": started,
            "run_config": run_config,
            "status": state["status"],
            "failure_reason": failure_reason,
            "flags": flags,
            "error": error,
            "prediction": parsed,
            "raw_response": result,
            "finish_reasons": state["finish_reasons"],
            "output_truncated": "length" in state["finish_reasons"],
            "n_tool_calls": state["n_tool_calls"],
            "n_tool_errors": state["n_tool_model_errors"],          # caused by the model only
            "n_tool_model_errors": state["n_tool_model_errors"],
            "n_tool_infra_retries": state["n_tool_infra_retries"],
            "n_mcp_reconnects": state["n_mcp_reconnects"],
            "n_results_nonempty": state["n_results_nonempty"],
            "n_results_empty": state["n_results_empty"],
            "max_identical_calls": state["max_identical_calls"],
            "text_analysis": text_info,
            "n_turns_used": state["n_turns_used"],
            "max_turns": state["max_turns"],
            "n_masked_observations": state["n_masked_observations"],
            "context_chars_per_call": state["context_chars_per_call"],
            "tool_calls_log": state["tool_calls_log"],
            "trajectory": state["trajectory"],
            "prompt_tokens": (state.get("kg_tokens") or {}).get("prompt_tokens") if kg
                             else sum_tokens(state["usage_per_call"], "prompt_tokens"),
            "completion_tokens": (state.get("kg_tokens") or {}).get("completion_tokens") if kg
                                 else sum_tokens(state["usage_per_call"], "completion_tokens"),
            "total_tokens": (state.get("kg_tokens") or {}).get("total_tokens") if kg
                            else sum_tokens(state["usage_per_call"], "total_tokens"),
            "kg_extra": state.get("kg_extra"),  # DatasetChat: KG size, calls per step
        })
        processed.add(sample["paper_id"])

        print(f"\nSTATUS: {state['status']} | failure={failure_reason} | flags={','.join(flags) or '-'}"
              f"\n  tool_calls={state['n_tool_calls']} | results={state['n_results_nonempty']} "
              f"| empty={state['n_results_empty']} | model_errors={state['n_tool_model_errors']} "
              f"| infra_retries={state['n_tool_infra_retries']} | max_identical={state['max_identical_calls']} "
              f"| turns={state['n_turns_used']} | masked={state['n_masked_observations']}")
        print("PARSED JSON:", json.dumps(parsed, indent=2, ensure_ascii=False)[:1500])

        # ---- Infrastruktur dauerhaft kaputt? -> lieber frueh abbrechen ----
        if error is not None and error["category"] == "infra":
            n_infra_left += 1
            consecutive_infra += 1
            if consecutive_infra >= MAX_CONSECUTIVE_INFRA_FAILURES:
                print(f"\nABORT: {consecutive_infra} samples in a row with an infra error "
                      f"(last: {error['message'][:300]}). Infra samples are computed again "
                      f"automatically on the next start.")
                print_run_summary(output_path, n_infra_left)
                sys.exit(3)
        else:
            consecutive_infra = 0

    print_run_summary(output_path, n_infra_left)
    # exit 4 = done, but some samples had an infra error -> start again
    sys.exit(4 if n_infra_left else 0)
