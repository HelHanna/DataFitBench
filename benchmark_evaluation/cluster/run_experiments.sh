#!/bin/bash
# ==================================================
# Retrieval runs for ONE model: agentic baseline and/or DatasetChat, all configurations
# of one experiment.
#
#   bash benchmark_evaluation/cluster/run_experiments.sh <experiment> "<model config>" [options]
#
# All models of an experiment at once: submit main.sub / grid.sub / ablation.sub, or run
# run_all.sh <submit file> without HTCondor.
#
# Run from the repository root. The script starts a vLLM server for the model (one per context window), checks the MCP
# server and the model's tool calls (preflight_checks.py) and runs every configuration
# of the experiment with 01_run_retrieval.py.
#
# Experiments
#   grid      hyperparameter grid of the agentic baselines, 100-paper subset   -> v4/
#             context 16k/32k x sampling default/greedy x results per search 10/free
#   ablation  DatasetChat ablation, 100-paper subset                           -> v4_kg/
#             12 settings (S0 ... S3, each with and without judgment)
#             x context 16k/32k x sampling default/greedy
#   main      main configuration on the full benchmark (307 papers)            -> v5/, v5_kg/
#             greedy, 32k context; baseline with 10 results per search, DatasetChat S3
#
# Model config: "<HF model>|<tool-call parser>|<env>|<reasoning parser>|<tp>|<extra vLLM args>"
#   env   default | tf514   (tf514 = Transformers 5.14.1, required by Gemma 4)
#   tp    tensor-parallel size = number of GPUs (default 1)
#   extra vLLM args without spaces (use "="), e.g. --quantization=fp8
#   example: "Qwen/Qwen3-14B|hermes|default|qwen3|1|"
#
# Options (override the defaults of the experiment; comma-separated lists)
#   --systems baseline,kg        main: both; grid: baseline; ablation: kg
#   --ctx 16384,32768            context windows
#   --temps default,0            default = sampling settings of the model's generation_config.json,
#                                0 = greedy decoding
#   --search-limits 10,free      baseline only: results per search (free = chosen by the model)
#   --settings s0,s0_nj,...      DatasetChat settings (see datasetchat/datasetchat_agent.py)
#
# Environment variables (all optional)
#   HF_TOKEN           Hugging Face token (otherwise taken from `hf auth login`)
#   BENCHMARK_SUBSET   queries of the 100-paper subset (default benchmark_subset.jsonl)
#   BENCHMARK_FULL     queries of the 307 papers       (default benchmark.jsonl)
#   RESULTS_ROOT       where v4/, v4_kg/, v5/, v5_kg/ and logs/ are written (default .)
#   CONDA_SH           conda init script (default $HOME/miniconda3/etc/profile.d/conda.sh)
#   CONDA_ENV          conda env with vLLM, LiteLLM and the MCP client (default vllm_py312)
#   TF514_ENV          path of the Gemma-4 env (default $HOME/conda_envs/vllm_py312_tf514;
#                      created from CONDA_ENV + transformers==5.14.1 if missing)
#
# Exit codes (used by the retry rule of the .sub files)
#   0 = all done
#   4 = done, but samples with infrastructure errors are left -> a rerun computes only these
#   3 = aborted, infrastructure permanently down (MCP server, HF token)
#   1 = setup error (environment, vLLM start, tool-call probe) or vLLM crashed
# Finished samples are skipped when a run is restarted.
# ==================================================
set -uo pipefail   # deliberately no "set -e": one failed configuration must not stop the others

usage() { sed -n '2,54p' "$0" | sed 's/^# \{0,1\}//'; exit 2; }
[ $# -ge 2 ] || usage
EXPERIMENT="$1"; CFG="$2"; shift 2

IFS='|' read -r MODEL PARSER ENV RPARSER TP EXTRA <<< "$CFG"
TP="${TP:-1}"; ENV="${ENV:-default}"
read -ra EXTRA_ARGS <<< "${EXTRA:-}"
[ -n "$MODEL" ] && [ -n "$PARSER" ] || usage

# ---------- experiment settings ----------
ALL_KG_SETTINGS="s0,s0_nj,s1_1,s1_1_nj,s1,s1_nj,s2,s2_nj,s2b,s2b_nj,s3,s3_nj"
case "$EXPERIMENT" in
    grid)     RUN_TAG="v4"; BENCHMARK="${BENCHMARK_SUBSET:-benchmark_subset.jsonl}"
              SYSTEMS="baseline"; CTX="16384,32768"; TEMPS="default,0"; LIMITS="10,free"
              SETTINGS="$ALL_KG_SETTINGS" ;;
    ablation) RUN_TAG="v4"; BENCHMARK="${BENCHMARK_SUBSET:-benchmark_subset.jsonl}"
              SYSTEMS="kg"; CTX="16384,32768"; TEMPS="default,0"; LIMITS="10,free"
              SETTINGS="$ALL_KG_SETTINGS" ;;
    main)     RUN_TAG="v5"; BENCHMARK="${BENCHMARK_FULL:-benchmark.jsonl}"
              SYSTEMS="baseline,kg"; CTX="32768"; TEMPS="0"; LIMITS="10"
              SETTINGS="s3" ;;
    *) echo "Unknown experiment '$EXPERIMENT' (allowed: grid | ablation | main)"; exit 2 ;;
esac

while [ $# -gt 0 ]; do
    case "$1" in
        --systems)       SYSTEMS="$2"; shift 2 ;;
        --ctx)           CTX="$2"; shift 2 ;;
        --temps)         TEMPS="$2"; shift 2 ;;
        --search-limits) LIMITS="$2"; shift 2 ;;
        --settings)      SETTINGS="$2"; shift 2 ;;
        *) echo "Unknown option '$1'"; usage ;;
    esac
done
IFS=',' read -ra SYSTEM_LIST <<< "$SYSTEMS"
IFS=',' read -ra CTX_LIST <<< "$CTX"
IFS=',' read -ra TEMP_LIST <<< "$TEMPS"
IFS=',' read -ra LIMIT_LIST <<< "$LIMITS"
IFS=',' read -ra SETTING_LIST <<< "$SETTINGS"

# identical for all models and experiments
MAX_TURNS=20                 # baseline: safety net only
MAX_OUTPUT_TOKENS=4096
SEED=42
STARTUP_TIMEOUT=3600         # seconds until the vLLM server must be ready
GPU_MEM_UTIL=0.90

# ---------- paths ----------
EVAL_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RETRIEVAL="${EVAL_DIR}/01_run_retrieval.py"
PREFLIGHT="${EVAL_DIR}/preflight_checks.py"
RESULTS_ROOT="${RESULTS_ROOT:-.}"
LOG_DIR="${RESULTS_ROOT}/logs/${RUN_TAG}"
SAFE=$(echo "$MODEL" | tr '/' '_')
STAMP=$(date +%Y%m%d_%H%M%S)
SUMMARY_FILE="${LOG_DIR}/summary_${EXPERIMENT}_${SAFE}_${STAMP}.txt"
mkdir -p "$LOG_DIR"
[ -f "$BENCHMARK" ] || { echo "Benchmark file not found: $BENCHMARK"; exit 1; }

out_dir_of() {   # baseline -> v4 / v5, DatasetChat -> v4_kg / v5_kg
    if [ "$1" = "kg" ]; then echo "${RESULTS_ROOT}/${RUN_TAG}_kg"; else echo "${RESULTS_ROOT}/${RUN_TAG}"; fi
}

record() { echo "[$1] $MODEL $2" | tee -a "$SUMMARY_FILE"; }

FINAL_RC=0
update_rc() {    # priority of the job's exit code: 3 > 4 > 1 > 0
    local rc=$1
    if [ "$rc" -eq 3 ]; then FINAL_RC=3
    elif [ "$rc" -eq 4 ] && [ "$FINAL_RC" -ne 3 ]; then FINAL_RC=4
    elif [ "$rc" -ne 0 ] && [ "$FINAL_RC" -eq 0 ]; then FINAL_RC=1
    fi
}

echo "========== HOST: $(hostname) | $EXPERIMENT | MODEL: $MODEL | parser=$PARSER | env=$ENV" \
     "| reasoning=${RPARSER:-none} | tp=$TP | extra=${EXTRA:-none} =========="
echo "systems=${SYSTEM_LIST[*]} | ctx=${CTX_LIST[*]} | temps=${TEMP_LIST[*]}" \
     "| search limits=${LIMIT_LIST[*]} | settings=${SETTING_LIST[*]} | benchmark=$BENCHMARK"
nvidia-smi

# ---------- environment ----------
# FlashInfer's sampler compiles a kernel on first use and needs nvcc, which the cluster nodes lack
export VLLM_USE_FLASHINFER_SAMPLER=0
export OPENAI_API_KEY="EMPTY"   # the local vLLM server checks no key, but LiteLLM requires one

CONDA_SH="${CONDA_SH:-$HOME/miniconda3/etc/profile.d/conda.sh}"
CONDA_ENV="${CONDA_ENV:-vllm_py312}"
if [ -f "$CONDA_SH" ]; then
    source "$CONDA_SH"
    conda activate "$CONDA_ENV" || { record FAIL "conda env '$CONDA_ENV' not found"; exit 1; }
fi
PY="$(command -v python)"
PY_SERVER="$PY"

export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
if [[ -z "${HF_TOKEN:-}" || "$HF_TOKEN" == "hf_..." ]]; then
    for f in "$HF_HOME/token" "$HOME/.cache/huggingface/token"; do
        [ -s "$f" ] && { HF_TOKEN=$(tr -d '[:space:]' < "$f"); break; }
    done
fi
if [[ "${HF_TOKEN:-}" != hf_* ]]; then
    record FAIL "no valid HF_TOKEN (set it or run 'hf auth login')"; exit 1
fi
export HF_TOKEN

# Gemma 4 needs Transformers 5.14.1 -> separate env with otherwise identical packages
TF514_ENV="${TF514_ENV:-$HOME/conda_envs/vllm_py312_tf514}"
ensure_tf514_env() {
    "$TF514_ENV/bin/python" -c "import vllm, transformers, sys; sys.exit(0 if transformers.__version__.startswith('5.14') else 1)" \
        2>/dev/null && return 0
    echo "========== creating env $TF514_ENV =========="
    rm -rf "$TF514_ENV"
    "$PY" -m pip freeze | grep -v -E '^transformers==| @ file:' > "${TF514_ENV}.requirements.txt"
    conda create -p "$TF514_ENV" python=3.12 -y || return 1
    "$TF514_ENV/bin/python" -m pip install -r "${TF514_ENV}.requirements.txt" "transformers==5.14.1" || return 1
}
if [ "$ENV" = "tf514" ]; then
    mkdir -p "$(dirname "$TF514_ENV")"
    exec 9> "${TF514_ENV}.lock"   # two jobs must not create the env at the same time
    flock 9
    ensure_tf514_env; ok=$?
    flock -u 9
    [ "$ok" -eq 0 ] || { record FAIL "tf514 env could not be created ($TF514_ENV)"; exit 1; }
    PY_SERVER="$TF514_ENV/bin/python"
fi

# HTCondor may pass the GPUs as UUIDs -> vLLM needs the nvidia-smi indices
export CUDA_DEVICE_ORDER=PCI_BUS_ID
IFS=',' read -ra GPU_LIST <<< "${CUDA_VISIBLE_DEVICES:-0}"
IDX=()
for g in "${GPU_LIST[@]}"; do
    if [[ "$g" == GPU-* ]]; then
        i=$(nvidia-smi --query-gpu=index,uuid --format=csv,noheader | tr -d ' ' \
            | awk -F, -v s="$g" 'index($2, s) == 1 {print $1}')
        [ -z "$i" ] && { record FAIL "assigned GPU $g not found"; exit 1; }
        IDX+=("$i")
    else
        IDX+=("$g")
    fi
done
if [ "${#IDX[@]}" -lt "$TP" ]; then
    record FAIL "needs $TP GPUs (tp), but only ${#IDX[@]} are assigned"; exit 1
fi
export CUDA_VISIBLE_DEVICES=$(IFS=,; echo "${IDX[*]:0:$TP}")
echo "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES (tp=$TP)"

# versions, for the description of the setup
{
    echo "date: $(date -Iseconds)"; echo "host: $(hostname)"; echo "model: $MODEL"
    "$PY_SERVER" -c "import vllm, transformers; print('vllm', vllm.__version__, '| transformers', transformers.__version__)"
    "$PY" -c "import litellm, importlib.metadata as m; print('litellm', m.version('litellm'))"
    nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=name,memory.total,driver_version --format=csv,noheader
} > "${LOG_DIR}/environment_${EXPERIMENT}_${SAFE}_${STAMP}.txt" 2>&1

# ---------- MCP preflight: without the MCP server every run would be worthless ----------
if ! "$PY" "$PREFLIGHT" mcp 2>&1 | tee "${LOG_DIR}/mcp_preflight_${SAFE}_${STAMP}.log"; then
    record FAIL "MCP preflight failed"; exit 3
fi

# ---------- vLLM server ----------
SERVER_PID=""
PORT=""

wait_for_gpu_free() {
    for _ in $(seq 1 60); do
        used=$(nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=memory.used --format=csv,noheader,nounits \
               | awk '{s+=$1} END {print s+0}')
        [ "$used" -lt 2000 ] && return 0
        sleep 5
    done
    echo "WARNING: GPU memory not released after 5 minutes."
    return 1
}

stop_vllm() {
    [ -z "$SERVER_PID" ] && return 0
    kill -TERM -- "-$SERVER_PID" 2>/dev/null || kill -TERM "$SERVER_PID" 2>/dev/null
    for _ in $(seq 1 30); do kill -0 "$SERVER_PID" 2>/dev/null || break; sleep 2; done
    kill -KILL -- "-$SERVER_PID" 2>/dev/null
    wait "$SERVER_PID" 2>/dev/null
    SERVER_PID=""
    wait_for_gpu_free
}
trap stop_vllm EXIT
trap 'exit 130' INT TERM

start_vllm() {   # start_vllm <ctx>  -> 0 = ready, 1 = failed
    local ctx=$1 waited=0
    local vllm_log="${LOG_DIR}/vllm_${SAFE}_ctx${ctx}_${STAMP}.log"
    local reasoning_args=()
    [ -n "$RPARSER" ] && reasoning_args=(--reasoning-parser "$RPARSER")
    wait_for_gpu_free
    # free port: no conflict with other vLLM servers on the same node
    PORT=$("$PY" -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1]); s.close()')
    setsid "$PY_SERVER" -m vllm.entrypoints.openai.api_server \
        --model "$MODEL" --host 127.0.0.1 --port "$PORT" \
        --dtype auto --tensor-parallel-size "$TP" --max-model-len "$ctx" \
        --gpu-memory-utilization "$GPU_MEM_UTIL" --enforce-eager \
        --enable-auto-tool-choice --tool-call-parser "$PARSER" "${reasoning_args[@]}" "${EXTRA_ARGS[@]}" \
        > "$vllm_log" 2>&1 &
    SERVER_PID=$!
    until curl -s "http://127.0.0.1:${PORT}/v1/models" > /dev/null; do
        if ! kill -0 "$SERVER_PID" 2>/dev/null; then
            grep -nE "out of memory|OutOfMemory|Killed|NCCL|ValueError|RuntimeError|Error" "$vllm_log" | tail -20
            record FAIL "ctx=$ctx: vLLM start failed (see $vllm_log)"; SERVER_PID=""; return 1
        fi
        if [ "$waited" -ge "$STARTUP_TIMEOUT" ]; then
            record FAIL "ctx=$ctx: vLLM start timeout after ${STARTUP_TIMEOUT}s (see $vllm_log)"; stop_vllm; return 1
        fi
        sleep 5; waited=$((waited + 5))
    done
    grep -iE "sampling param|generation config" "$vllm_log" | head -5   # actual default sampling settings

    # does a structured tool call arrive? (tool-call parser + chat template)
    local probe_log="${LOG_DIR}/probe_${SAFE}_ctx${ctx}_${STAMP}.log"
    "$PY" "$PREFLIGHT" llm --api-base "http://127.0.0.1:${PORT}/v1" \
        --model "$MODEL" --max-tokens "$MAX_OUTPUT_TOKENS" 2>&1 | tee "$probe_log"
    if [ "${PIPESTATUS[0]}" -ne 0 ]; then
        record FAIL "ctx=$ctx: tool-call probe failed -> skipped (see $probe_log)"; stop_vllm; return 1
    fi
    return 0
}

# ---------- one configuration ----------
run_one() {   # run_one <system> <variant name> <extra args of 01_run_retrieval.py ...>
    local system=$1 variant=$2; shift 2
    local out_dir; out_dir=$(out_dir_of "$system")
    local client_log="${LOG_DIR}/client_${SAFE}_${variant}_${STAMP}.log"
    mkdir -p "$out_dir"
    echo "---------- $MODEL | $variant ----------"
    "$PY" "$RETRIEVAL" \
        --system "$system" --provider vllm --model "$MODEL" \
        --api-base "http://127.0.0.1:${PORT}/v1" \
        --benchmark "$BENCHMARK" --run-tag "$RUN_TAG" --out-dir "$out_dir" \
        --max-output-tokens "$MAX_OUTPUT_TOKENS" --seed "$SEED" \
        --tool-cache "${out_dir}/tool_cache_${SAFE}.jsonl" \
        --no-preflight "$@" \
        2>&1 | tee "$client_log"
    local rc=${PIPESTATUS[0]}
    local summary
    summary=$(grep -m1 '^RUN SUMMARY: ' "$client_log" | sed 's/^RUN SUMMARY: //')
    case "$rc" in
        0) record OK   "$variant | $summary" ;;
        4) record WARN "$variant: done, samples with infrastructure errors left -> rerun the job | $summary" ;;
        3) record FAIL "$variant: aborted, infrastructure down (see $client_log) | $summary" ;;
        *) record FAIL "$variant: exit code $rc (see $client_log)" ;;
    esac
    update_rc "$rc"
}

# ---------- main loop: one vLLM server per context window ----------
for ctx in "${CTX_LIST[@]}"; do
    if ! start_vllm "$ctx"; then update_rc 1; continue; fi
    crashed=0
    for temp in "${TEMP_LIST[@]}"; do
        temp_args=()
        [ "$temp" != "default" ] && temp_args=(--temperature "$temp")
        for system in "${SYSTEM_LIST[@]}"; do
            if [ "$system" = "baseline" ]; then
                for lim in "${LIMIT_LIST[@]}"; do
                    lim_args=()
                    [ "$lim" != "free" ] && lim_args=(--fixed-search-limit "$lim")
                    run_one baseline "ctx${ctx}_temp${temp}_lim${lim}" \
                        --max-turns "$MAX_TURNS" --max-model-len "$ctx" "${temp_args[@]}" "${lim_args[@]}"
                    kill -0 "$SERVER_PID" 2>/dev/null || { crashed=1; break 3; }
                done
            elif [ "$system" = "kg" ]; then
                for setting in "${SETTING_LIST[@]}"; do
                    run_one kg "ctx${ctx}_temp${temp}_kg-${setting}" \
                        --setting "$setting" --max-model-len "$ctx" "${temp_args[@]}"
                    kill -0 "$SERVER_PID" 2>/dev/null || { crashed=1; break 3; }
                done
            else
                record FAIL "unknown system '$system' (allowed: baseline, kg)"; update_rc 1
            fi
        done
    done
    if [ "$crashed" -eq 1 ]; then
        # remaining configurations of this context window are skipped
        record FAIL "ctx=$ctx: vLLM crashed during the runs (see ${LOG_DIR}/vllm_${SAFE}_ctx${ctx}_${STAMP}.log)"
        SERVER_PID=""; update_rc 1
        continue
    fi
    stop_vllm
done

echo "========== DONE: $MODEL $EXPERIMENT (exit $FINAL_RC) | summary: $SUMMARY_FILE =========="
exit "$FINAL_RC"
