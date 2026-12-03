"""Utility: collect the sampling and serving settings of all runs into one comparison table
(appendix "Sampling Settings").

Usage
  python utils/collect_sampling_settings.py v4 v4_kg v5 v5_kg --scripts benchmark_evaluation \\
      --hf --out sampling_summary

- reads every *.config.json below the given folders (recursively)
- --hf: also downloads generation_config.json of every model from the Hugging Face Hub, i.e. the
  defaults that vLLM applies when temperature/top_p/... are not set ("default sampling");
  needs `pip install huggingface_hub` and, for gated models (Llama, Gemma), HF_TOKEN
- --scripts: also searches *.sh / *.sub / *.py / *.txt files for `vllm serve` calls and reports
  the serving flags (reasoning parser, tool-call parser, quantization, ...) per model
Writes <out>.csv (one row per run) and <out>.md (compact tables to paste back).
"""
import argparse, csv, json, re, shlex, sys
from collections import defaultdict, OrderedDict
from pathlib import Path

SAMPLING_KEYS = ["temperature", "top_p", "top_k", "min_p", "repetition_penalty",
                 "presence_penalty", "frequency_penalty", "seed", "max_tokens"]
RUN_KEYS = ["system", "setting", "model", "provider", "run_tag", "max_turns", "max_output_tokens",
            "max_model_len", "fixed_search_limit", "max_tool_output_chars", "loop_repeat_threshold",
            "max_infra_retries", "litellm_version", "mcp_version"]
SERVE_FLAGS = ["--reasoning-parser", "--tool-call-parser", "--enable-auto-tool-choice", "--chat-template",
               "--quantization", "--dtype", "--kv-cache-dtype", "--max-model-len", "--tensor-parallel-size",
               "--gpu-memory-utilization", "--generation-config", "--override-generation-config",
               "--enable-reasoning", "--max-num-seqs", "--enforce-eager"]


def load_configs(folders):
    rows = []
    for folder in folders:
        for p in sorted(Path(folder).rglob("*.config.json")):
            try:
                c = json.loads(p.read_text(encoding="utf-8"))
            except Exception as e:
                print(f"skip {p}: {e}", file=sys.stderr)
                continue
            r = OrderedDict((k, c.get(k)) for k in RUN_KEYS)
            g = c.get("gen_kwargs") or {}
            for k in SAMPLING_KEYS:
                v = g.get(k, c.get(k))
                r["gen_" + k] = v
            r["temperature_setting"] = "default" if c.get("temperature") is None else c.get("temperature")
            extra = sorted(set(g) - set(SAMPLING_KEYS))
            r["gen_other"] = json.dumps({k: g[k] for k in extra}) if extra else ""
            r["file"] = str(p)
            rows.append(r)
    return rows


def hf_defaults(models):
    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        print("huggingface_hub not installed; skipping --hf", file=sys.stderr)
        return {}
    out = {}
    for m in sorted(models):
        try:
            p = hf_hub_download(m, "generation_config.json")
            out[m] = json.loads(Path(p).read_text(encoding="utf-8"))
        except Exception as e:
            out[m] = {"error": type(e).__name__}
    return out


def serve_flags(folder):
    found = defaultdict(lambda: defaultdict(set))
    for p in Path(folder).rglob("*"):
        if p.suffix not in (".sh", ".sub", ".py", ".txt", ".bash") or not p.is_file():
            continue
        try:
            text = p.read_text(encoding="utf-8", errors="ignore").replace("\\\n", " ")
        except Exception:
            continue
        for line in text.splitlines():
            if "vllm serve" not in line and "vllm.entrypoints" not in line:
                continue
            try:
                toks = shlex.split(line, posix=True)
            except ValueError:
                toks = line.split()
            model = "?"
            if "serve" in toks and toks.index("serve") + 1 < len(toks):
                model = toks[toks.index("serve") + 1]
            if "--model" in toks and toks.index("--model") + 1 < len(toks):
                model = toks[toks.index("--model") + 1]
            for i, t in enumerate(toks):
                key = t.split("=")[0]
                if key in SERVE_FLAGS:
                    if "=" in t:
                        val = t.split("=", 1)[1]
                    elif i + 1 < len(toks) and not toks[i + 1].startswith("--"):
                        val = toks[i + 1]
                    else:
                        val = "on"
                    found[model][key].add(val)
            found[model]["_files"].add(p.name)
    return found


def md_table(header, rows):
    s = "| " + " | ".join(header) + " |\n|" + "---|" * len(header) + "\n"
    for r in rows:
        s += "| " + " | ".join("" if v is None else str(v) for v in r) + " |\n"
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folders", nargs="+")
    ap.add_argument("--hf", action="store_true")
    ap.add_argument("--scripts")
    ap.add_argument("--out", default="sampling_summary")
    a = ap.parse_args()

    rows = load_configs(a.folders)
    if not rows:
        sys.exit("no *.config.json found")
    with open(a.out + ".csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    md = f"# Sampling settings ({len(rows)} run configs)\n\n"
    # 1) distinct settings per model, system and decoding
    combos = defaultdict(lambda: defaultdict(set))
    for r in rows:
        key = (r["model"], r["system"], r["temperature_setting"])
        for k in ["gen_temperature", "gen_top_p", "gen_top_k", "gen_min_p", "gen_repetition_penalty",
                  "gen_presence_penalty", "gen_seed", "gen_max_tokens", "gen_other", "max_model_len",
                  "run_tag", "provider"]:
            combos[key][k].add("not sent" if r[k] is None else str(r[k]))
    hdr = ["model", "system", "decoding", "temperature", "top_p", "top_k", "min_p", "rep. pen.", "pres. pen.",
           "seed", "max_tokens", "other gen_kwargs", "context", "runs", "provider"]
    body = []
    for (m, s, t), d in sorted(combos.items(), key=lambda x: [str(v) for v in x[0]]):
        j = lambda k: "/".join(sorted(d[k]))
        body.append([m, s, t, j("gen_temperature"), j("gen_top_p"), j("gen_top_k"), j("gen_min_p"),
                     j("gen_repetition_penalty"), j("gen_presence_penalty"), j("gen_seed"), j("gen_max_tokens"),
                     j("gen_other"), j("max_model_len"), j("run_tag"), j("provider")])
    md += "## Values sent with the requests\n\n" + md_table(hdr, body) + "\n"

    # 2) model defaults that apply when a value is not sent
    if a.hf:
        D = hf_defaults({r["model"] for r in rows})
        keys = ["temperature", "top_p", "top_k", "min_p", "repetition_penalty", "do_sample"]
        body = [[m] + [D[m].get(k, "") for k in keys] + [D[m].get("error", "")] for m in sorted(D)]
        md += "## generation_config.json on the Hub (defaults of 'default sampling')\n\n" + \
              md_table(["model"] + keys + ["error"], body) + "\n"

    # 3) serving flags
    if a.scripts:
        F = serve_flags(a.scripts)
        body = []
        for m, d in sorted(F.items()):
            flags = "; ".join(f"{k} {'/'.join(sorted(v))}" for k, v in sorted(d.items()) if k != "_files")
            body.append([m, flags, ", ".join(sorted(d["_files"]))])
        md += "## vLLM serve flags found in scripts\n\n" + md_table(["model", "flags", "files"], body) + "\n"

    Path(a.out + ".md").write_text(md, encoding="utf-8")
    print(md)
    print(f"wrote {a.out}.csv and {a.out}.md")


if __name__ == "__main__":
    main()
