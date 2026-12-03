"""
Shared code of the agentic baseline (01_run_retrieval.py) and DatasetChat
(datasetchat/datasetchat_agent.py): the usage definitions, JSON extraction, the LLM
wrapper, and the infrastructure layer (HF token, MCP session, retries). Network, Hub and
server failures are therefore handled identically for both systems and are never counted
against the model.
"""
import asyncio
import contextlib
import json
import os
import re

import anyio
import litellm
from mcp import ClientSession, MCPError
from mcp.client.streamable_http import streamable_http_client
from mcp.shared._httpx_utils import create_mcp_http_client

USAGES = ["source", "pretraining", "training", "fine_tuning", "evaluation", "ablation"]

USAGE_DEFINITIONS = """The usages are defined as follows:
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
"""


THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)
FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)


def extract_json(text):
    """Robust JSON extraction, identical for baseline and DatasetChat:
    removes reasoning blocks (<think>...</think>, in case no reasoning parser is active),
    then tries fenced ```json blocks first and the outermost {...} last."""
    if not text:
        return {"error": "empty response", "raw": text}

    cleaned = THINK_RE.sub("", text)
    candidates = FENCE_RE.findall(cleaned)
    greedy = re.search(r"\{.*\}", cleaned, re.DOTALL)
    if greedy:
        candidates.append(greedy.group(0))

    if not candidates:
        return {"error": "no json", "raw": text}

    for c in candidates:
        try:
            return json.loads(c)
        except Exception:
            pass
    return {"error": "invalid json", "raw": text}


def tool_schema(tool):
    """MCP SDK versions differ: `input_schema` (newer) vs `inputSchema` (older)."""
    return getattr(tool, "input_schema", None) or getattr(tool, "inputSchema", None) or {}


def mcp_tool_to_openai_schema(tool):
    """Build an OpenAI-style function-tool schema from a live MCP tool description --
    shared by 01_run_retrieval.py's fully agentic run_agent() and datasetchat_agent.py's two
    tool-calling steps (query_understanding_agent, semantic_paper_search_agent), so both
    see the exact same live tool descriptions/schemas rather than two hand-maintained
    copies that could drift apart."""
    return {
        "type": "function",
        "function": {
            "name": tool.name,
            "description": tool.description or "",
            "parameters": tool_schema(tool) or {"type": "object", "properties": {}},
        },
    }


def usage_to_dict(usage):
    if usage is None:
        return None
    try:
        return {
            "prompt_tokens": getattr(usage, "prompt_tokens", None),
            "completion_tokens": getattr(usage, "completion_tokens", None),
            "total_tokens": getattr(usage, "total_tokens", None),
        }
    except Exception:
        return None


def sum_tokens(usage_list, key):
    total, found = 0, False
    for usage in usage_list:
        if usage and usage.get(key) is not None:
            total += usage[key]
            found = True
    return total if found else None



# ============================================================================
# Infrastructure layer (shared by baseline and DatasetChat)
# ============================================================================

HF_MCP_URL = "https://huggingface.co/mcp"

TOOL_TIMEOUT_S = 90
TOOL_RETRY_BACKOFF_S = [5, 20, 60, 120]   # wait before retry 1..4 of a tool / Hub call
TOOL_RECONNECT_FROM_ATTEMPT = 2           # from the 2nd retry on: rebuild the MCP session first
LLM_RETRY_BACKOFF_S = [10, 30, 90]        # wait before retry 1..3 of an LLM call (vLLM hiccup)

# An empty search result is a VALID result (model behaviour), not an error -> never retried
EMPTY_RESULT_MARKERS = ("No repositories found",)

# Error texts that point to infrastructure (rate limit, server down, network)
INFRA_TEXT_RE = re.compile(
    r"\b(429|500|502|503|504)\b|rate.?limit|too many requests|service unavailable|"
    r"bad gateway|gateway time-?out|timed? ?out|temporarily unavailable|"
    r"connection (reset|refused|error|closed|aborted)|internal server error|overloaded",
    re.IGNORECASE,
)


class ToolInfraError(Exception):
    """A tool / Hub call still fails with an infrastructure error after all retries."""


class LLMInfraError(Exception):
    """An LLM call still fails with a server/network error after all retries."""


LLM_INFRA_EXC = (litellm.Timeout, litellm.APIConnectionError, litellm.RateLimitError,
                 litellm.ServiceUnavailableError, litellm.InternalServerError)


def hf_token():
    tok = os.environ.get("HF_TOKEN", "").strip()
    if not tok or tok in ("hf_...", "EMPTY") or not tok.startswith("hf_"):
        return None
    return tok


@contextlib.asynccontextmanager
async def open_mcp_session(token=None):
    """MCP session with the HF token in the Authorization header (mcp>=2: headers go via
    an own httpx2 client, streamable_http_client has no headers parameter any more)."""
    headers = {"Authorization": f"Bearer {token}"} if token else None
    async with create_mcp_http_client(headers=headers) as http:
        async with streamable_http_client(HF_MCP_URL, http_client=http) as (read, write, *_):
            async with ClientSession(read, write) as session:
                await session.initialize()
                yield session


class McpConnection:
    """Holds the MCP session and can rebuild it after network failures."""

    def __init__(self, token):
        self.token = token
        self.stack = None
        self.session = None
        self.n_reconnects = 0

    async def connect(self):
        self.stack = contextlib.AsyncExitStack()
        self.session = await self.stack.enter_async_context(open_mcp_session(self.token))

    async def reconnect(self):
        await self.close()
        self.n_reconnects += 1
        await self.connect()

    async def close(self):
        if self.stack is not None:
            with contextlib.suppress(Exception):
                await self.stack.aclose()
        self.stack = None
        self.session = None


def flatten_exceptions(e):
    if isinstance(e, BaseExceptionGroup):
        out = []
        for sub in e.exceptions:
            out.extend(flatten_exceptions(sub))
        return out
    return [e]


TRANSPORT_EXC_NAMES = {
    "TimeoutError", "ConnectionError", "ConnectionResetError", "ConnectionRefusedError",
    "BrokenPipeError", "ClosedResourceError", "BrokenResourceError", "EndOfStream",
    "ReadTimeout", "WriteTimeout", "ConnectTimeout", "PoolTimeout", "ReadError",
    "WriteError", "ConnectError", "RemoteProtocolError", "NetworkError", "TransportError",
    "HTTPStatusError", "SSEError", "StreamError", "ProtocolError",
}


def is_transport_exception(e):
    """Network / transport errors (httpx2, anyio, requests, OS) -> infrastructure."""
    for cls in type(e).__mro__:
        if cls.__name__ in TRANSPORT_EXC_NAMES:
            return True
    return isinstance(e, OSError)


def result_is_error(result):
    # mcp>=2: snake_case "is_error"; mcp 1.x: "isError"
    v = getattr(result, "is_error", None)
    if v is None:
        v = getattr(result, "isError", False)
    return bool(v)


def result_texts(result):
    return [i.text for i in (getattr(result, "content", None) or []) if hasattr(i, "text")]


def result_text(result):
    return json.dumps(result_texts(result), ensure_ascii=False)


def save_jsonl_line(path, obj):
    from pathlib import Path
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False)
        f.write("\n")


def is_empty_result(text):
    return any(m in (text or "") for m in EMPTY_RESULT_MARKERS)


async def call_tool_robust(conn, name, arguments, entry, allow_reconnect=True):
    """Runs one MCP tool call. Infrastructure errors are retried (backoff, optionally with
    a fresh MCP session) and NEVER passed on as a model error.
    Returns (kind, texts):
        kind = "ok"          -> valid result (an empty search result is valid too!)
        kind = "model_error" -> error caused by the call itself (bad parameters, unknown
                                tool, ...); texts = [error message]
    Raises ToolInfraError if the infrastructure stays broken.
    allow_reconnect=False for callers that run many calls CONCURRENTLY on one session
    (DatasetChat): a reconnect would pull the session out from under the other calls; there
    a persistent failure goes up as ToolInfraError and the whole sample is redone."""
    entry.setdefault("infra_retries", 0)
    entry.setdefault("infra_errors", [])
    last_problem = None
    for attempt in range(len(TOOL_RETRY_BACKOFF_S) + 1):
        if attempt > 0:
            entry["infra_retries"] += 1
            entry["infra_errors"].append(str(last_problem)[:300])
            await anyio.sleep(TOOL_RETRY_BACKOFF_S[attempt - 1])
            if allow_reconnect and attempt >= TOOL_RECONNECT_FROM_ATTEMPT:
                try:
                    await conn.reconnect()
                except Exception as e:
                    last_problem = f"reconnect failed: {type(e).__name__}: {str(e)[:200]}"
                    continue
        if conn.session is None:
            last_problem = "no MCP session"
            continue
        try:
            with anyio.fail_after(TOOL_TIMEOUT_S):
                result = await conn.session.call_tool(name=name, arguments=arguments)
        except MCPError as e:
            msg = f"MCPError {e.code}: {e.message}"
            if INFRA_TEXT_RE.search(msg):
                last_problem = msg
                continue
            return "model_error", [msg]      # e.g. -32602 invalid params, -32601 unknown tool
        except Exception as e:
            leaves = flatten_exceptions(e)
            last_problem = "; ".join(f"{type(x).__name__}: {str(x)[:200]}" for x in leaves)
            continue                          # timeout / network / transport -> retry

        texts = result_texts(result)
        if result_is_error(result):
            joined = "\n".join(texts)
            if INFRA_TEXT_RE.search(joined):
                last_problem = f"tool returned infra error: {joined[:200]}"
                continue
            return "model_error", [joined]
        return "ok", texts

    raise ToolInfraError(f"{name}: infra failure after {len(TOOL_RETRY_BACKOFF_S)} retries: "
                         f"{str(last_problem)[:500]}")


async def acompletion_robust(**kwargs):
    """litellm.acompletion with retries for server/network errors (vLLM restart, timeout,
    overload). After all retries -> LLMInfraError (sample is redone, never scored).
    Every other error (e.g. BadRequest: context too long, template rejected) is raised
    unchanged -- that is a budget/model matter, not infrastructure."""
    last = None
    for attempt in range(len(LLM_RETRY_BACKOFF_S) + 1):
        if attempt > 0:
            await asyncio.sleep(LLM_RETRY_BACKOFF_S[attempt - 1])
        try:
            return await litellm.acompletion(**kwargs)
        except LLM_INFRA_EXC as e:
            last = e
            continue
    raise LLMInfraError(f"{type(last).__name__}: {str(last)[:500]}")


class LLM:
    """litellm wrapper: JSON-only calls, retry on unparsable output, usage tracking.
    Must be created inside a running event loop (creates a semaphore).

    Server/network errors are retried in acompletion_robust and, if they persist, raised as
    LLMInfraError (the sample is then redone) -- they are NOT swallowed into an empty
    result any more, which used to silently degrade DatasetChat's output.

    Every call is recorded in self.calls as {"tag", "ok", "finish_reason", "usage", ...}
    -- "tag" identifies which pipeline step made the call (e.g. "usage_detection",
    "tag_selection", "prefilter", "query_understanding"). Every call's actual output is
    always recorded, not just on failure: json_call stores "result" (the parsed JSON, or
    a raw preview if parsing failed); tool_call stores "tool_calls" (the [{"name","args"},
    ...] the model actually decided). Both are capped at RESULT_PREVIEW_CHARS so one huge
    judge response can't blow up the log for the whole run."""

    RESULT_PREVIEW_CHARS = 800

    def __init__(self, model, api_base=None, gen_kwargs=None, max_parallel=4):
        self.model = model
        self.api_base = api_base
        self.kw = gen_kwargs or {}
        self.usage = []
        self.finish_reasons = []
        self.errors = []
        self.calls = []
        self._sem = asyncio.Semaphore(max_parallel)

    async def json_call(self, system, user, retries=1, tag=None):
        for attempt in range(retries + 1):
            try:
                async with self._sem:
                    r = await acompletion_robust(
                        model=self.model,
                        api_base=self.api_base,
                        messages=[
                            {"role": "system", "content": system},
                            {"role": "user", "content": user},
                        ],
                        **self.kw,
                    )
            except LLMInfraError:
                raise
            except Exception as e:
                err = f"{type(e).__name__}: {str(e)[:300]}"
                self.errors.append(err)
                self.calls.append({"tag": tag, "attempt": attempt, "ok": False,
                                   "finish_reason": None, "usage": None, "error": err})
                continue
            usage = usage_to_dict(getattr(r, "usage", None))
            finish_reason = r.choices[0].finish_reason
            self.usage.append(usage)
            self.finish_reasons.append(finish_reason)
            content = r.choices[0].message.content
            data = extract_json(content)
            ok = not (data.get("error") and "raw" in data)
            # always record what the model actually said, not just on failure: the parsed
            # result on success, a raw preview of the unparsable text on failure
            result_preview = (json.dumps(data, ensure_ascii=False) if ok
                              else (content or ""))[:self.RESULT_PREVIEW_CHARS]
            self.calls.append({
                "tag": tag, "attempt": attempt, "ok": ok, "finish_reason": finish_reason,
                "usage": usage, "result": result_preview,
            })
            if ok:
                return data
        return {}

    async def tool_call(self, system, user, tools, tag=None):
        """Non-streamed tool-calling: the model decides which tool(s) to call and with
        what arguments; this returns that decision as [{"name", "args"}, ...] WITHOUT
        executing anything -- execution is the caller's job (different callers parse
        different tool outputs differently). Non-streamed means tc.function.name and
        .arguments are always complete in a single response; no fragment-reconstruction
        is needed (that was the actual bug in the old streamed version -- not tool-calling
        itself). An empty return means the model chose not to call a tool this turn."""
        try:
            async with self._sem:
                r = await acompletion_robust(
                    model=self.model, api_base=self.api_base,
                    messages=[{"role": "system", "content": system},
                              {"role": "user", "content": user}],
                    tools=tools, tool_choice="auto", stream=False,
                    **self.kw,
                )
        except LLMInfraError:
            raise
        except Exception as e:
            err = f"{type(e).__name__}: {str(e)[:300]}"
            self.errors.append(err)
            self.calls.append({"tag": tag, "ok": False, "finish_reason": None,
                               "usage": None, "n_tool_calls": 0, "tool_calls": [], "error": err})
            return []
        usage = usage_to_dict(getattr(r, "usage", None))
        finish_reason = r.choices[0].finish_reason
        self.usage.append(usage)
        self.finish_reasons.append(finish_reason)
        message = r.choices[0].message
        calls = []
        for tc in (message.tool_calls or []):
            try:
                args = json.loads(tc.function.arguments) if tc.function.arguments else {}
            except Exception:
                args = {}
            calls.append({"name": tc.function.name, "args": args})
        # always record what the model decided: the chosen tool calls, or -- if it chose
        # none -- whatever prose it answered with instead (useful to see why it didn't call)
        self.calls.append({
            "tag": tag, "ok": True, "finish_reason": finish_reason, "usage": usage,
            "n_tool_calls": len(calls), "tool_calls": calls,
            "content_preview": None if calls else (message.content or "")[:self.RESULT_PREVIEW_CHARS],
        })
        return calls
