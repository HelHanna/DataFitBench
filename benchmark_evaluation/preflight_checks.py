"""
Benchmark evaluation: checks that run before the retrieval runs.

Called by cluster/run_experiments.sh before any run starts, and by 01_run_retrieval.py
itself unless --no-preflight is given.

  python preflight_checks.py mcp
      Is HF_TOKEN set? Is the Hugging Face MCP server reachable, and does it accept the
      token (hf_whoami)? Does a test search return results?
      Exit 1 if not: then every run would be worthless, so the job is aborted.

  python preflight_checks.py llm --api-base URL --model NAME [--max-tokens N]
      Does this model, with its vLLM tool-call parser, return a structured tool call?
      Exit 0 = OK, 1 = no tool call (most likely a wrong parser or a chat template
      without tool support).
"""
import argparse
import asyncio
import json
import sys

import anyio

from common import (hf_token, open_mcp_session, mcp_tool_to_openai_schema,
                    result_is_error, result_text, TOOL_TIMEOUT_S)


async def check_mcp():
    tok = hf_token()
    if tok is None:
        print("ERROR: HF_TOKEN is missing or a placeholder ('hf_...').")
        return 1
    async with open_mcp_session(tok) as s:
        tools = [t.name for t in (await s.list_tools()).tools]
        print("Tools:", tools)
        if "hf_whoami" in tools:
            with anyio.fail_after(TOOL_TIMEOUT_S):
                r = await s.call_tool(name="hf_whoami", arguments={})
            who = result_text(r)
            print("hf_whoami:", who[:300])
            low = who.lower()
            if result_is_error(r) or any(x in low for x in
                                          ("anonymous", "not authenticated", "not logged", "unauthorized")):
                print("ERROR: the MCP server does not accept the token.")
                return 1
        with anyio.fail_after(TOOL_TIMEOUT_S):
            r = await s.call_tool(name="hub_repo_search",
                                  arguments={"query": "math", "repo_types": ["dataset"], "limit": 3})
        text = result_text(r)
        print("hub_repo_search('math'):", text[:300].replace("\\n", " "))
        if result_is_error(r) or "No repositories found" in text:
            print("ERROR: the test search returns no results.")
            return 1
    print("MCP PREFLIGHT OK")
    return 0


async def check_llm(api_base, model, max_tokens):
    import litellm
    async with open_mcp_session(hf_token()) as s:
        mcp_tools = (await s.list_tools()).tools
    tools = [mcp_tool_to_openai_schema(t) for t in mcp_tools]
    names = {t.name for t in mcp_tools}
    msgs = [{"role": "user", "content":
             "Use the hub_repo_search tool to search the Hugging Face Hub for datasets "
             "about 'math'. Call the tool now."}]
    r = await litellm.acompletion(model=f"openai/{model}", api_base=api_base, messages=msgs,
                                  tools=tools, tool_choice="auto", max_tokens=max_tokens,
                                  temperature=0, timeout=600)
    msg = r.choices[0].message
    calls = msg.tool_calls or []
    content = (msg.content or "")
    print(f"finish_reason={r.choices[0].finish_reason} | tool_calls={len(calls)}")
    if calls:
        tc = calls[0]
        try:
            args = json.loads(tc.function.arguments or "{}")
        except Exception:
            args = None
        print(f"first call: {tc.function.name}({tc.function.arguments[:200] if tc.function.arguments else ''})")
        if tc.function.name in names and isinstance(args, dict):
            print("LLM TOOL PROBE OK")
            return 0
        print("LLM TOOL PROBE FAILED: a call arrives, but its name or arguments are invalid.")
        return 1
    if any(n in content for n in names) or "<tool_call>" in content or "[TOOL_CALLS]" in content:
        print("LLM TOOL PROBE FAILED: the tool call is in the answer TEXT "
              "-> wrong --tool-call-parser (or the output was cut off).")
    else:
        print("LLM TOOL PROBE FAILED: the model calls no tool "
              "-> the chat template may not support tools, or the model ignores them.")
    print("Answer:", content[:500])
    return 1


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Checks before the retrieval runs")
    p.add_argument("what", choices=["mcp", "llm"])
    p.add_argument("--api-base")
    p.add_argument("--model")
    p.add_argument("--max-tokens", type=int, default=4096)
    a = p.parse_args()
    try:
        if a.what == "mcp":
            rc = asyncio.run(check_mcp())
        else:
            rc = asyncio.run(check_llm(a.api_base, a.model, a.max_tokens))
    except Exception as e:
        print(f"ERROR: {type(e).__name__}: {str(e)[:500]}")
        rc = 1
    sys.exit(rc)
