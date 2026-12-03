"""
Benchmark evaluation, step 02: characterise every dataset returned by a retrieval system.

Collects all unique dataset IDs from the retrieval results (01_run_retrieval.py) and
describes each dataset from its information on the Hugging Face Hub (metadata, dataset
card, splits and example rows from the datasets server). An LLM (GPT-5.2) derives the
task, modality, domain, dataset nature and signals (labels, queries, ...) of the dataset.
IDs that do not resolve to a Hub dataset (invented IDs, models, spaces) are recorded with
their failure category instead. Optionally, a snapshot of the popularity metadata
(downloads, likes) is stored (--snapshot-hub-metadata), which is used for RQ3.

The annotation is per dataset and shared by all runs: a dataset is annotated only once.

Implementation:
  * --workers N datasets are processed in parallel (Hub and OpenAI calls are I/O-bound).
  * ONE shared gate for all Hugging Face requests (huggingface.co + datasets-server):
      - spaces requests out to at most --hub-rps requests per second,
      - a 429 in ANY worker pauses ALL workers (Retry-After respected).
  * Every Hub call goes through hub_call(): 429 / 5xx / network errors are retried
    with backoff instead of being logged as permanent failures.
  * Transient failures are NEVER stored as permanent findings:
      - HfHubHTTPError 429/5xx           -> "transient_hub"        (errors bucket, retried)
      - diagnosis of a 404 interrupted   -> "diagnosis_incomplete" (errors bucket, retried)
      - README / gated-access check fail -> the whole dataset is retried, no degraded annotation
  * Login is enforced: the token is taken from HF_TOKEN / .env or from `hf auth login`
    (`huggingface-cli login`), checked with whoami(), and used for EVERY request.
    Without a token the script stops (override: --allow-anonymous).
  * OpenAI rate limits (429) get a longer backoff; an exhausted quota stops the run cleanly.
  * Failure entries carry "checked_at" (UTC), so a bad run can be identified later.
  * Progress line with throughput and ETA; log lines carry the dataset name.
  * --skip-hub-metadata: skip the popularity snapshot during annotation
    (fill it later with --snapshot-hub-metadata [--force], which is parallel as well).
  * Ctrl+C / SIGTERM: queued datasets are dropped, running ones finish, failures/stats are saved.

Input:  v4/*.jsonl, v4_kg/*.jsonl, v5/*.jsonl, v5_kg/*.jsonl (retrieval results)
Output: returned_datasets/dataset_characterisations.jsonl
        returned_datasets/dataset_lookup_failures.jsonl (IDs that could not be annotated + reason)
        returned_datasets/dataset_characterisation_stats.json
"""
import os
import re
import sys
import glob
import time
import json
import shutil
import signal
import argparse
import platform
import threading
import subprocess
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone

import requests
from huggingface_hub import HfApi, hf_hub_download
from openai import OpenAI, APIConnectionError, RateLimitError
from dotenv import load_dotenv

try:
    from huggingface_hub.errors import (
        RepositoryNotFoundError, GatedRepoError, DisabledRepoError, HFValidationError,
        HfHubHTTPError,
    )
except ImportError:  # older huggingface_hub versions
    from huggingface_hub.utils import (
        RepositoryNotFoundError, GatedRepoError, DisabledRepoError, HFValidationError,
        HfHubHTTPError,
    )

load_dotenv()

# Flush every line, so logs are complete when output is piped to a file / tee.
try:
    sys.stdout.reconfigure(line_buffering=True)
except Exception:
    pass

client = OpenAI(timeout=180)

MAX_RETRIES = 5              # datasets-server requests (5xx / 429)
VIEWER_TIMEOUT = 60          # datasets-server /rows can be slow for large datasets
VIEWER_TIMEOUT_RETRIES = 3   # timeouts per viewer request before giving up
VIEWER_FALLBACK = False      # --viewer-fallback: metadata-only instead of retrying later
RETRY_BACKOFF_BASE = 5
TIMEOUT = 30
NETWORK_WAIT_MAX = 30 * 60   # max. seconds to wait for connectivity (e.g. after wake-up)
NETWORK_POLL = 20            # seconds between connectivity checks

HUB_MAX_ATTEMPTS = 6                         # per single Hub request
HUB_RETRY_STATUSES = {429, 500, 502, 503, 504}
DATASET_MAX_ATTEMPTS = 3                     # whole dataset, after hub_call gave up
LLM_MAX_RETRIES = 6

DEFAULT_WORKERS = 6
DEFAULT_HUB_RPS = 3.0        # max. Hub requests per second over ALL workers


# ============================================================
# HUGGING FACE LOGIN
# ============================================================

def resolve_hf_token():
    """HF_TOKEN from the environment / .env, otherwise the token stored by
    `hf auth login` / `huggingface-cli login`."""
    token = os.getenv("HF_TOKEN") or os.getenv("HUGGING_FACE_HUB_TOKEN")
    if not token:
        try:
            from huggingface_hub import get_token
            token = get_token()
        except Exception:
            token = None
    return token or None


HF_TOKEN = resolve_hf_token()
if HF_TOKEN:
    os.environ["HF_TOKEN"] = HF_TOKEN  # every huggingface_hub call picks it up as well

# ============================================================
# PATHS
# ============================================================
# Layout (flat files, one per model/run):
#   v4/<model>_<setting>_<turn>.jsonl      <- retrieval results (step 01) (baselines)
#   v4_kg/<...>.jsonl                      <- retrieval results (step 01) (DatasetChat)
#   returned_datasets/...                          <- steps 02-04 (per DATASET, model-independent)
RESULTS_DIR = "v4"
SHARED_DIR = "returned_datasets"

# Only files directly inside the result folders (NOT recursive), so
# logs/ and merged/ are never picked up as inputs.
INPUT_GLOBS = [os.path.join("v4", "*.jsonl"),          # baselines, 100 papers
               os.path.join("v4_kg", "*.jsonl"),       # DatasetChat, 100 papers
               os.path.join("v5", "*.jsonl"),          # baselines, 307 papers
               os.path.join("v5_kg", "*.jsonl")]       # DatasetChat, 307 papers
# Missing folders are fine (glob finds nothing there).

# Files in the result folders that are NOT retrieval results (step 01)
EXCLUDE_PREFIXES = ("tool_cache_",)
EXCLUDE_SUFFIXES = (".errors.jsonl", ".summary.jsonl", ".summary.json", ".config.json")
OUTPUT_FILE = os.path.join(SHARED_DIR, "dataset_characterisations.jsonl")
FAILED_FILE = os.path.join(SHARED_DIR, "dataset_lookup_failures.jsonl")
STATS_FILE = os.path.join(SHARED_DIR, "dataset_characterisation_stats.json")

README_SECTION_HEADERS = [
    "supported tasks and leaderboards",
    "supported tasks",
    "dataset summary",
    "uses",
    "direct use",
    "direct use and limitations",
    "intended uses",
]
README_MAX_CHARS = 2000  # bound total pulled README content
SAMPLE_FIELD_MAX_CHARS = 1000  # bound any single sample-row field value


# ============================================================
# THREADING INFRASTRUCTURE
# ============================================================

STOP = threading.Event()          # set on Ctrl+C / SIGTERM / fatal error
WRITE_LOCK = threading.Lock()     # appends to OUTPUT_FILE
_PRINT_LOCK = threading.Lock()
_TLS = threading.local()          # current dataset of this worker (for log lines)


class Stopped(BaseException):
    """Raised inside workers once STOP is set. BaseException on purpose, so the
    generic `except Exception` retry loops do not swallow it."""


class FatalError(BaseException):
    """Unrecoverable for the whole run (e.g. OpenAI quota exhausted)."""


def sleep_or_stop(seconds):
    if seconds > 0:
        if STOP.wait(seconds):
            raise Stopped()
    elif STOP.is_set():
        raise Stopped()


def log(msg):
    ds = getattr(_TLS, "ds", None)
    with _PRINT_LOCK:
        print(f"    [{ds}] {msg}" if ds else msg)


def now_iso():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def fmt_duration(seconds):
    seconds = int(max(0, seconds))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h}h{m:02d}m" if h else f"{m}m{s:02d}s"


# ============================================================
# KEEP AWAKE (incl. lid closed)
# ============================================================

class KeepAwake:
    """
    mode="lid":  no idle sleep AND keep running with the lid closed
    mode="idle": no idle sleep (closing the lid still sleeps)
    mode="off":  do nothing
    """

    def __init__(self, mode):
        self.mode = mode
        self._procs = []  # helper processes that may be terminated on exit (NOT restore watchers)

    def __enter__(self):
        if self.mode == "off":
            print("💤 Keep-awake disabled -- the run pauses whenever the laptop sleeps.")
            return self
        system = platform.system()
        try:
            if system == "Linux":
                self._linux()
            elif system == "Darwin":
                self._macos()
            elif system == "Windows":
                self._windows()
            else:
                print(f"⚠️  Keep-awake not supported on {system}; continuing without it.")
        except Exception as e:
            print(f"⚠️  Keep-awake setup failed ({e}); continuing without it.")
        return self

    def __exit__(self, *exc):
        for p in self._procs:
            try:
                p.terminate()
            except Exception:
                pass
        if platform.system() == "Windows":
            try:
                import ctypes
                ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)  # ES_CONTINUOUS only
            except Exception:
                pass
        return False

    # ---------- Linux ----------
    def _linux(self):
        if os.environ.get("CHARACTERISE_INHIBITED") == "1":
            print("🔒 Running under systemd-inhibit (sleep"
                  + (" + lid switch" if self.mode == "lid" else "") + " blocked).")
            return
        if not shutil.which("systemd-inhibit"):
            print("⚠️  systemd-inhibit not found -- sleep cannot be blocked from here.")
            return

        what = "sleep:idle:handle-lid-switch" if self.mode == "lid" else "sleep:idle"
        base = ["systemd-inhibit", f"--what={what}", "--who=step6-annotation",
                "--why=Long-running dataset annotation", "--mode=block"]

        test = subprocess.run(base + ["true"], capture_output=True, text=True)
        if test.returncode != 0:
            print(f"⚠️  systemd-inhibit refused ({test.stderr.strip()}); "
                  f"try --keep-awake idle or run on a server.")
            return

        print(f"🔒 Restarting under systemd-inhibit (--what={what}) ...")
        env = dict(os.environ, CHARACTERISE_INHIBITED="1")
        # Replaces this process (no threads are running yet); the inhibitor lock is
        # released automatically when the script ends, however it ends.
        os.execvpe("systemd-inhibit", base + [sys.executable] + sys.argv, env)

    # ---------- macOS ----------
    def _macos(self):
        # -i: no idle sleep, -s: no system sleep while on AC power, -w: ends with our PID
        self._procs.append(subprocess.Popen(["caffeinate", "-i", "-s", "-w", str(os.getpid())]))
        print("🔒 caffeinate active (idle/system sleep blocked; -s only applies on AC power).")
        if self.mode != "lid":
            return

        out = subprocess.run(["pmset", "-g"], capture_output=True, text=True).stdout
        m = re.search(r"SleepDisabled\s+(\d)", out)
        if m and m.group(1) == "1":
            print("🔒 SleepDisabled is already 1 -- closing the lid will not sleep.")
            return

        print("🔑 Lid-closed mode needs `sudo pmset -a disablesleep 1` "
              "(password asked once, setting restored automatically).")
        if subprocess.run(["sudo", "-v"]).returncode != 0:
            print("⚠️  sudo failed -- closing the lid WILL put the Mac to sleep.")
            return

        pid = os.getpid()
        # Root watcher: disables lid sleep, waits until this script is gone
        # (for ANY reason, incl. kill -9), then restores the setting.
        watcher = (f"pmset -a disablesleep 1; "
                   f"while kill -0 {pid} 2>/dev/null; do sleep 5; done; "
                   f"pmset -a disablesleep 0")
        subprocess.Popen(["sudo", "-n", "sh", "-c", watcher],
                         start_new_session=True,  # survives Ctrl+C in the terminal
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        time.sleep(1)
        print("🔒 Lid-close sleep disabled until this script ends. "
              "Manual restore if ever needed: sudo pmset -a disablesleep 0")

    # ---------- Windows ----------
    def _windows(self):
        import ctypes
        ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
        ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)
        print("🔒 Idle sleep blocked (SetThreadExecutionState).")
        if self.mode != "lid":
            return

        q = subprocess.run(["powercfg", "/query", "SCHEME_CURRENT", "SUB_BUTTONS", "LIDACTION"],
                           capture_output=True, text=True)
        # Last two hex values are the current AC and DC lid actions
        # (language-independent, also works on German Windows).
        vals = re.findall(r"0x([0-9a-fA-F]{8})", q.stdout)
        if len(vals) >= 2:
            ac, dc = (int(v, 16) for v in vals[-2:])
        else:
            ac, dc = 1, 1  # Windows default: sleep
            print("⚠️  Could not read the current lid action; will restore it to 'Sleep'.")

        for cmd in (
            ["powercfg", "/setacvalueindex", "SCHEME_CURRENT", "SUB_BUTTONS", "LIDACTION", "0"],
            ["powercfg", "/setdcvalueindex", "SCHEME_CURRENT", "SUB_BUTTONS", "LIDACTION", "0"],
            ["powercfg", "/setactive", "SCHEME_CURRENT"],
        ):
            subprocess.run(cmd, check=True, capture_output=True)

        restore = (f"Wait-Process -Id {os.getpid()} -ErrorAction SilentlyContinue; "
                   f"powercfg /setacvalueindex SCHEME_CURRENT SUB_BUTTONS LIDACTION {ac}; "
                   f"powercfg /setdcvalueindex SCHEME_CURRENT SUB_BUTTONS LIDACTION {dc}; "
                   f"powercfg /setactive SCHEME_CURRENT")
        DETACHED_PROCESS, CREATE_NEW_PROCESS_GROUP = 0x00000008, 0x00000200
        subprocess.Popen(["powershell", "-NoProfile", "-WindowStyle", "Hidden", "-Command", restore],
                         creationflags=DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP)
        print("🔒 Lid action set to 'do nothing' (restored automatically when the script ends). "
              "Keep the laptop plugged in.")


# ============================================================
# ERROR TYPES
# ============================================================

class HFApiError(Exception):
    """Permanent failure of the datasets-server preview API."""


class NotFoundError(HFApiError):
    pass


class ServerError(HFApiError):
    def __init__(self, status_code):
        super().__init__(f"Server error {status_code}")
        self.status_code = status_code


class EmptyResponseError(HFApiError):
    pass


class TransientError(Exception):
    """Network / rate-limit / overload errors that may succeed later.
    Deliberately NOT a subclass of HFApiError, so inspect_dataset's
    metadata-only fallback does not swallow it and persist a degraded
    annotation (e.g. right after waking from standby)."""


class ViewerUnavailable(TransientError):
    """The datasets-server (viewer) did not answer in time / kept answering 5xx.
    The dataset itself exists. Handled separately from other transient errors:
    no extra whole-dataset retries (the request was already retried), and
    optionally a metadata-only fallback (--viewer-fallback)."""


def hub_status(e):
    """HTTP status of a huggingface_hub / requests / httpx error, or None."""
    return getattr(getattr(e, "response", None), "status_code", None)


def is_network_exception(e):
    if isinstance(e, TransientError):
        return True
    if isinstance(e, (requests.exceptions.ConnectionError, requests.exceptions.Timeout)):
        return True
    # huggingface_hub >= 1.0 uses httpx; LocalEntryNotFoundError = download failed offline
    name = type(e).__name__
    return any(k in name for k in ("ConnectError", "ConnectTimeout", "ReadTimeout", "ReadError",
                                   "TimeoutException", "NetworkError", "RemoteProtocolError",
                                   "LocalEntryNotFound"))


def is_transient(e):
    return hub_status(e) in HUB_RETRY_STATUSES or is_network_exception(e)


# ============================================================
# NETWORK RESILIENCE
# ============================================================

def wait_for_network(max_wait=NETWORK_WAIT_MAX, poll=NETWORK_POLL):
    """Blocks until huggingface.co is reachable (e.g. after wake-up / Wi-Fi drop)."""
    start = time.time()
    announced = False
    while time.time() - start < max_wait:
        try:
            requests.head("https://huggingface.co", timeout=10)
            if announced:
                log("🌐 Network reachable again.")
            return True
        except requests.exceptions.RequestException:
            if not announced:
                log(f"🌐 No network -- waiting up to {max_wait // 60} min ...")
                announced = True
            sleep_or_stop(poll)
    log("🌐 Network still unreachable, giving up waiting.")
    return False


# ============================================================
# SHARED HUB GATE (rate limit + global pause on 429)
# ============================================================

class HubGate:
    """Every request to huggingface.co / datasets-server passes wait() first.
    - at most `rps` requests per second over ALL workers
    - pause(s) blocks ALL workers for s seconds (after a 429), because the
      rate limit is per account/IP: other workers would only prolong it."""

    def __init__(self, rps):
        self._lock = threading.Lock()
        self._next = 0.0
        self._paused_until = 0.0
        self.interval = 0.0
        self.set_rate(rps)

    def set_rate(self, rps):
        self.interval = 1.0 / rps if rps and rps > 0 else 0.0

    def pause(self, seconds):
        with self._lock:
            until = time.monotonic() + seconds
            if until > self._paused_until:
                self._paused_until = until
                log(f"⏸️  Hub rate limit -- ALL workers pause {seconds:.0f}s")

    def wait(self):
        while True:
            with self._lock:
                now = time.monotonic()
                if now < self._paused_until:
                    delay, reserved = self._paused_until - now, False
                else:
                    slot = max(now, self._next)
                    self._next = slot + self.interval
                    delay, reserved = slot - now, True
            sleep_or_stop(delay)
            if reserved:
                return


GATE = HubGate(DEFAULT_HUB_RPS)


def _retry_after_seconds(response, default):
    """Retry-After can be seconds OR an HTTP date; fall back to default
    if it isn't a plain integer."""
    value = getattr(response, "headers", {}).get("Retry-After") if response is not None else None
    try:
        return max(1, int(value))
    except (TypeError, ValueError):
        return default


def _backoff(status, attempt, response=None):
    """429: pause all workers (Retry-After or 30s, 60s, 120s, ... max 300s).
    5xx: only this worker waits (5s, 10s, 20s, ... max 120s)."""
    if status == 429:
        GATE.pause(_retry_after_seconds(response, min(30 * 2 ** (attempt - 1), 300)))
    else:
        sleep_or_stop(min(RETRY_BACKOFF_BASE * 2 ** (attempt - 1), 120))


def hub_call(fn, *args, **kwargs):
    """Runs one huggingface_hub call through the gate, retrying 429 / 5xx /
    network errors. Everything else (404, gated, validation, ...) is raised
    immediately. After HUB_MAX_ATTEMPTS the last error is raised."""
    for attempt in range(1, HUB_MAX_ATTEMPTS + 1):
        GATE.wait()
        try:
            return fn(*args, **kwargs)
        except Exception as e:
            if attempt == HUB_MAX_ATTEMPTS:
                raise
            status = hub_status(e)
            if status in HUB_RETRY_STATUSES:
                log(f"⚠️  Hub {status} ({getattr(fn, '__name__', 'call')}), "
                    f"attempt {attempt}/{HUB_MAX_ATTEMPTS}")
                _backoff(status, attempt, getattr(e, "response", None))
                continue
            if is_network_exception(e):
                log(f"🌐 {type(e).__name__}, attempt {attempt}/{HUB_MAX_ATTEMPTS}")
                wait_for_network()
                continue
            raise


def _build_headers():
    headers = {}
    if HF_TOKEN:
        headers["Authorization"] = f"Bearer {HF_TOKEN}"
    return headers


# ============================================================
# HF DATASETS-SERVER API
# ============================================================

def _api_get(url, params, context=""):
    headers = _build_headers()

    timeouts = 0
    for attempt in range(1, MAX_RETRIES + 1):
        GATE.wait()
        try:
            r = requests.get(url, params=params, headers=headers, timeout=VIEWER_TIMEOUT)
        except requests.exceptions.Timeout as e:
            # Network is fine, the viewer is just slow/overloaded: back off
            # (15s, 30s, 60s) instead of retrying immediately.
            timeouts += 1
            if timeouts >= VIEWER_TIMEOUT_RETRIES:
                raise ViewerUnavailable(f"{type(e).__name__} x{timeouts} [{context}]")
            wait = 15 * 2 ** (timeouts - 1)
            log(f"⏳ Viewer timeout [{context}] ({timeouts}/{VIEWER_TIMEOUT_RETRIES}), waiting {wait}s")
            sleep_or_stop(wait)
            continue
        except requests.exceptions.ConnectionError as e:
            log(f"⚠️  Netzwerkfehler [{context}]: {type(e).__name__} (Versuch {attempt}/{MAX_RETRIES})")
            wait_for_network()
            continue

        if r.status_code == 200:
            try:
                data = r.json()
            except Exception:
                raise HFApiError(f"Invalid JSON response [{context}]")
            if "error" in data:
                raise HFApiError(f"API error [{context}]: {data['error']}")
            return data

        elif r.status_code == 429:
            log(f"⚠️  Rate limit [{context}] (Versuch {attempt}/{MAX_RETRIES})")
            _backoff(429, attempt, r)
            continue

        elif r.status_code == 404:
            raise NotFoundError(f"Not found (404) [{context}]")

        elif r.status_code == 500:
            # datasets-server answers 500 for datasets it cannot preview
            # (permanent) -> metadata-only fallback, as before
            raise ServerError(500)

        elif r.status_code in (502, 503, 504):
            log(f"⚠️  Server-Ausfall {r.status_code} [{context}] (Versuch {attempt}/{MAX_RETRIES})")
            _backoff(r.status_code, attempt)
            continue

        else:
            # Includes 401/403 (e.g. gated), 501 and any other unexpected
            # status. Treated as permanent failures of the datasets-server
            # preview API -- NOT of the dataset itself.
            raise HFApiError(f"Unerwarteter HTTP-Status {r.status_code} [{context}]")

    raise ViewerUnavailable(f"Maximale Versuche ({MAX_RETRIES}) erreicht [{context}]")


def get_splits(dataset_name):
    url = "https://datasets-server.huggingface.co/splits"
    data = _api_get(url, {"dataset": dataset_name}, context=f"{dataset_name}/splits")
    splits = data.get("splits", [])
    if not splits:
        raise EmptyResponseError(f"No splits found for {dataset_name}")
    return splits


def fetch_rows(dataset_name, config, split, n=1):
    """Sample row(s) of a split. Tries /first-rows first (the viewer's preview of
    the first rows, kept under 1 MB by shortening big cells) and only falls back
    to /rows, which has to read the Parquet data on request -- slow for image /
    audio datasets, whose row groups contain the media bytes."""
    try:
        return _fetch_first_rows(dataset_name, config, split, n)
    except HFApiError:
        pass  # no preview for this split (404/500/empty) -> try /rows
    return _fetch_rows_endpoint(dataset_name, config, split, n)


def _fetch_first_rows(dataset_name, config, split, n=1):
    url = "https://datasets-server.huggingface.co/first-rows"
    params = {"dataset": dataset_name, "config": config, "split": split}
    context = f"{dataset_name}/{config}/{split} first-rows"
    data = _api_get(url, params, context=context)
    rows = [row["row"] for row in data.get("rows", [])][:n]
    if not rows:
        raise EmptyResponseError(f"No rows returned [{context}]")
    return rows


def _fetch_rows_endpoint(dataset_name, config, split, n=1):
    url = "https://datasets-server.huggingface.co/rows"
    params = {
        "dataset": dataset_name,
        "config": config,
        "split": split,
        "offset": 0,
        "length": n
    }
    context = f"{dataset_name}/{config}/{split}"
    data = _api_get(url, params, context=context)
    rows = [row["row"] for row in data.get("rows", [])]
    if not rows:
        raise EmptyResponseError(f"No rows returned [{context}]")
    return rows


# ============================================================
# METADATA HELPERS
# ============================================================

def get_tags_by_prefix(info, prefix):
    """Generic helper: filter HF dataset tags by a given prefix.
    Used for both 'benchmark:' and 'task_categories:' tags -- these are
    deterministic, structured metadata that HF already provides, so we
    extract them without any LLM involved."""
    tags = getattr(info, "tags", None) or []
    prefix_lower = prefix.lower()
    return [t for t in tags if t.lower().startswith(prefix_lower)]


def get_benchmark_tags(info):
    return get_tags_by_prefix(info, "benchmark:")


def get_task_category_tags(info):
    """HF's own structured task label, e.g. 'task_categories:question-answering'.
    Kept SEPARATE from the LLM-inferred task field on purpose: feeding this
    straight into the LLM prompt would make it anchor heavily on HF's own
    labels. Store it as an independent, deterministic signal to cross-check
    the LLM output against later, rather than as ground truth fed into the
    prompt."""
    return get_tags_by_prefix(info, "task_categories:")


def fetch_readme_usage_sections(dataset_id):
    """
    Downloads the dataset's README.md and extracts only the sections most
    likely to state intended usage explicitly (e.g. "Supported Tasks and
    Leaderboards", "Uses"). Bounded to README_MAX_CHARS.
    Returns "" if there is no README or none of the target sections exist.
    Transient errors (429/5xx/network after all retries) are RAISED, so the
    dataset is retried instead of being annotated without its README.
    """
    try:
        readme_path = hub_call(
            hf_hub_download,
            repo_id=dataset_id,
            filename="README.md",
            repo_type="dataset",
            token=HF_TOKEN,
        )
    except Exception as e:
        if is_transient(e):
            raise
        return ""  # no README, gated without access, ...

    try:
        with open(readme_path, "r", encoding="utf-8", errors="ignore") as f:
            content = f.read()
    except Exception:
        return ""

    # strip YAML frontmatter if present
    if content.startswith("---"):
        end = content.find("---", 3)
        if end != -1:
            content = content[end + 3:]

    collected = []
    capturing = False

    for line in content.split("\n"):
        stripped = line.strip()

        if stripped.startswith("#"):
            header_text = stripped.lstrip("#").strip()
            if any(target in header_text.lower() for target in README_SECTION_HEADERS):
                capturing = True
                collected.append(f"## {header_text}")
            else:
                capturing = False
            continue

        if capturing and stripped:
            collected.append(stripped)

    result = "\n".join(collected).strip()
    return result[:README_MAX_CHARS]


def truncate_sample_row(sample, max_chars=SAMPLE_FIELD_MAX_CHARS):
    """
    Caps the length of every individual field value in a sample row.
    Some datasets (e.g. bookcorpusopen) store an entire book/document
    in a single field, which alone can exceed the model's context
    window. Truncating per-field keeps the prompt bounded no matter how
    large any one field happens to be.
    """
    truncated = {}
    for k, v in sample.items():
        if isinstance(v, str) and len(v) > max_chars:
            truncated[k] = v[:max_chars] + f"... [truncated, {len(v)} chars total]"
        elif isinstance(v, (list, dict)):
            s = json.dumps(v, default=str)
            if len(s) > max_chars:
                truncated[k] = s[:max_chars] + f"... [truncated, {len(s)} chars total]"
            else:
                truncated[k] = v
        else:
            truncated[k] = v
    return truncated


# ============================================================
# POPULARITY SNAPSHOT (RQ3) -- never shown to the annotation model
# ============================================================

HUB_METADATA_EXPAND = ["downloads", "downloadsAllTime", "likes", "createdAt", "lastModified"]


def _iso(value):
    if value is None:
        return None
    return value.isoformat() if hasattr(value, "isoformat") else str(value)


def fetch_hub_metadata(api, dataset_id):
    """Popularity snapshot of one dataset.
    downloads           = Hub download count of the LAST 30 DAYS (the number shown on
                          the Hub and used by DatasetChat's authority score)
    downloads_all_time  = cumulative download count
    Raises on errors; callers decide what to do."""
    try:
        info = hub_call(api.dataset_info, dataset_id, expand=HUB_METADATA_EXPAND)
    except TypeError:  # very old huggingface_hub without `expand`
        info = hub_call(api.dataset_info, dataset_id)
    return {
        "retrieved_at": now_iso(),
        "downloads": getattr(info, "downloads", None),
        "downloads_all_time": getattr(info, "downloads_all_time", None),
        "likes": getattr(info, "likes", None),
        "created_at": _iso(getattr(info, "created_at", None)),
        "last_modified": _iso(getattr(info, "last_modified", None)),
    }


def fetch_hub_metadata_safe(api, dataset_id):
    """Like fetch_hub_metadata (incl. its retries), but never raises; a failure
    is stored as {"error": ...} and retried by --snapshot-hub-metadata."""
    try:
        return fetch_hub_metadata(api, dataset_id)
    except Exception as e:
        return {"retrieved_at": now_iso(), "error": f"{type(e).__name__}: {str(e)[:200]}"}


# ============================================================
# ACCESS STATUS (gated / private / public)
# ============================================================

def check_gated_access(api, repo_id):
    """True = token has access, False = gated without access, None = unknown.
    Transient errors are raised (-> dataset retried, no 'unknown' stored)."""
    auth_check = getattr(api, "auth_check", None)  # newer huggingface_hub versions
    if auth_check is None:
        return None
    try:
        hub_call(auth_check, repo_id, repo_type="dataset")
        return True
    except GatedRepoError:
        return False
    except Exception as e:
        if is_transient(e):
            raise
        return None


def determine_access_status(api, dataset_id, gated, private, viewer_available):
    """
    Gated datasets are REAL: their metadata is public and dataset_info()
    succeeds, only files/preview need accepted terms. So gated datasets
    never end up in the 'not found' branch -- they are always distinguishable
    from hallucinated names.
    """
    if gated:
        if viewer_available:
            return "gated_access_granted"
        access = check_gated_access(api, dataset_id)
        return {True: "gated_access_granted",
                False: "gated_no_access",
                None: "gated_access_unknown"}[access]
    if private:
        return "private_accessible"
    return "public"


def inspect_dataset(dataset_id, api):
    """
    Builds dataset_info for annotation. Raises if the repo itself cannot be
    resolved (categorized by the caller). A permanent failure of the
    datasets-server preview (loading script, gated, no viewer support,
    500/501, ...) falls back to metadata-only evidence. Transient errors
    are NOT swallowed -- they propagate, so a dataset is never saved in a
    degraded state because of a rate limit or a network drop.
    """
    info = hub_call(api.dataset_info, dataset_id)

    gated = getattr(info, "gated", False) or False     # False / "auto" / "manual"
    private = bool(getattr(info, "private", False))

    description = getattr(info, "description", None) or ""
    benchmark_tags = get_benchmark_tags(info)
    is_benchmark = len(benchmark_tags) > 0
    hf_task_category_tags = get_task_category_tags(info)
    readme_usage_sections = fetch_readme_usage_sections(dataset_id)

    splits = []
    columns = {}
    sample = {}
    viewer_available = True
    viewer_exc_name = None

    try:
        splits_info = get_splits(dataset_id)
        chosen = next((s for s in splits_info if s["split"] == "train"), splits_info[0])
        config = chosen["config"]
        sample_split = chosen["split"]

        rows = fetch_rows(dataset_id, config, sample_split, n=1)
        raw_sample = rows[0]
        sample = truncate_sample_row(raw_sample)

        # Column types from the ORIGINAL row: the truncated sample turns
        # large lists/dicts into str, which would report wrong types.
        for k, v in raw_sample.items():
            columns[k] = type(v).__name__

        splits = list(dict.fromkeys(s["split"] for s in splits_info))

    except HFApiError as e:
        viewer_available = False
        viewer_exc_name = type(e).__name__
        splits, columns, sample = [], {}, {}
    except ViewerUnavailable:
        if not VIEWER_FALLBACK:
            raise  # -> "viewer_unavailable", retried in a later run
        # explicit opt-in: annotate without preview, marked so it can be redone
        # later with --redo-viewer-fallback
        viewer_available = False
        viewer_exc_name = "ViewerUnavailable"
        splits, columns, sample = [], {}, {}

    hf_status = determine_access_status(api, dataset_id, gated, private, viewer_available)

    viewer_error = None
    if not viewer_available:
        viewer_error = ("gated" if hf_status in ("gated_no_access", "gated_access_unknown")
                        else viewer_exc_name)
        log(f"ℹ️  No preview ({viewer_error}); using description/README/tags only.")

    return {
        "name": dataset_id,
        "description": description[:500],
        "readme_usage_sections": readme_usage_sections,
        "splits": splits,
        "columns": columns,
        "sample": sample,
        "is_benchmark": is_benchmark,
        "benchmark_tags": benchmark_tags,
        "hf_task_category_tags": hf_task_category_tags,
        "viewer_available": viewer_available,
        "viewer_error": viewer_error,
        "gated": gated,
        "private": private,
        "hf_status": hf_status,
    }


# ============================================================
# DIAGNOSIS OF UNRESOLVABLE DATASET NAMES
# ============================================================
# Every function here RAISES on transient errors (after retries) instead of
# silently returning "unknown"/"no match". process_dataset then stores the
# dataset as "diagnosis_incomplete" (errors bucket -> retried next run), so a
# rate-limited run can no longer turn into wrong permanent findings.

def _hub_entity_exists(kind, name):
    """kind = 'users' | 'organizations'. True / False (404) / None (other status)."""
    url = f"https://huggingface.co/api/{kind}/{name}/overview"
    for attempt in range(1, HUB_MAX_ATTEMPTS + 1):
        GATE.wait()
        try:
            r = requests.get(url, headers=_build_headers(), timeout=TIMEOUT)
        except requests.exceptions.RequestException:
            if attempt == HUB_MAX_ATTEMPTS:
                raise
            wait_for_network()
            continue
        if r.status_code == 200:
            return True
        if r.status_code == 404:
            return False
        if r.status_code in HUB_RETRY_STATUSES:
            if attempt == HUB_MAX_ATTEMPTS:
                raise TransientError(f"HTTP {r.status_code} [{kind}/{name}]")
            _backoff(r.status_code, attempt, r)
            continue
        return None  # e.g. 401/403: genuinely unknown


def namespace_exists(namespace):
    """Does 'namespace' exist as an HF user or organization?"""
    results = [_hub_entity_exists("users", namespace),
               _hub_entity_exists("organizations", namespace)]
    if True in results:
        return True
    if all(r is False for r in results):
        return False
    return None


def other_repo_type(api, repo_id):
    """Returns 'model' / 'space' if the ID exists as a non-dataset repo."""
    repo_exists = getattr(api, "repo_exists", None)
    if repo_exists is None:
        return None
    for repo_type in ("model", "space"):
        try:
            if hub_call(repo_exists, repo_id, repo_type=repo_type):
                return repo_type
        except Exception as e:
            if is_transient(e):
                raise
    return None


def find_hf_candidates(api, name, limit=3):
    """Best-effort Hub search on the repo-name part (typos, renamed repos,
    wrong namespace, paper-style names)."""
    query = name.split("/")[-1].strip()
    candidates = []
    for q in dict.fromkeys([query, query.replace(" ", "-"), query.replace(" ", "_")]):
        if not q:
            continue
        try:
            # list_datasets is lazy: the request happens while iterating,
            # so the iteration must be inside hub_call
            candidates += hub_call(lambda q=q: [d.id for d in api.list_datasets(search=q, limit=limit)])
        except Exception as e:
            if is_transient(e):
                raise
    return list(dict.fromkeys(candidates))[:limit]


def categorize_hf_error(e):
    # Order matters: GatedRepoError is a subclass of RepositoryNotFoundError.
    if isinstance(e, HFValidationError):
        return "unresolved"
    if isinstance(e, GatedRepoError):
        return "gated_metadata_blocked"
    if isinstance(e, DisabledRepoError):
        return "disabled_repo"
    if isinstance(e, RepositoryNotFoundError):
        return "unresolved"
    if isinstance(e, ViewerUnavailable):   # before is_network_exception (subclass of TransientError)
        return "viewer_unavailable"
    if hub_status(e) in HUB_RETRY_STATUSES:
        return "transient_hub"
    if is_network_exception(e):
        return "transient_network"
    return f"hf_other__{type(e).__name__}"


def diagnose_unresolved(api, name, exc):
    """
    Note: the Hub answers 404 for BOTH non-existent and private repos (on
    purpose). 'Hallucinated' can therefore only be approximated -- the
    strongest signal is a namespace that does not exist at all.
    Raises on transient errors (caller stores 'diagnosis_incomplete').
    """
    details = {}

    if isinstance(exc, HFValidationError):
        base = "invalid_format"   # e.g. "Penn Treebank" -> paper-style name
    else:
        other = other_repo_type(api, name)
        if other:
            details["exists_as"] = other
            return f"wrong_repo_type__{other}", details

        if "/" not in name:
            base = "not_found__bare_name"
        else:
            ns = name.split("/", 1)[0]
            ns_exists = namespace_exists(ns)
            details["namespace_exists"] = ns_exists
            if ns_exists is False:
                base = "not_found__namespace_missing"
            elif ns_exists is True:
                base = "not_found__namespace_exists"
            else:
                base = "not_found__namespace_unknown"

    candidates = find_hf_candidates(api, name)
    details["hf_candidates"] = candidates
    return base + ("__similar_ids_found" if candidates else "__no_hf_match"), details


# ============================================================
# LLM ANNOTATION
# ============================================================

def build_split_structure(splits):
    val_aliases = {"validation", "valid", "val", "dev"}
    test_aliases = {"test", "eval", "evaluation"}

    return {
        "splits": splits,
        "has_validation_split": any(s.lower() in val_aliases for s in splits),
        "has_test_split": any(s.lower() in test_aliases for s in splits),
    }


def extract_json(text: str) -> dict:
    """Strips markdown code fences and parses JSON robustly, even if the
    model wraps its output in ```json ... ``` despite instructions not to."""
    text = text.strip()
    if text.startswith("```"):
        text = text.strip("`")
        if text.lower().startswith("json"):
            text = text[4:]
        text = text.strip()
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1:
        text = text[start:end + 1]
    return json.loads(text)


SYSTEM_PROMPT = """
You are a dataset characterization expert.

Your task is to characterize a Hugging Face dataset based ONLY on
observable evidence provided in:
- dataset name
- dataset description
- README sections stating supported tasks / intended uses (if provided)
- column names and column types
- dataset splits
- a single sample row
- Hugging Face metadata explicitly provided in the input

Some datasets have no available column/sample-row preview. In that
case, base your annotation only on the dataset name, description,
README sections, and HF metadata provided -- do not guess structural
details you were not given.

Do NOT use external knowledge about the dataset.
Do NOT infer properties merely from a dataset name if they are not
supported by the provided evidence.

Your output has three purposes:

1. DATASET NATURE
   A small set of broad dataset types describing what kind of dataset
   this is (independent of the specific ML task).

2. CANONICAL TASK HYPOTHESIS
   One or more high-level machine learning tasks represented by the
   dataset, with a free-form specific task description and evidence.

3. EXPLICIT DATASET USAGE
   Usage stated explicitly in the description or README usage sections.
   Never infer usage from dataset structure alone.

==================================================
DATASET NATURE
==================================================

Use the definitions strictly. A dataset may have multiple values. Assign
a value only if clearly supported by observable evidence; omit if
uncertain rather than guessing.

Allowed dataset_nature values:

raw_corpus:
A collection of largely unprocessed text or documents without
task-specific annotations. Do NOT assign this if the primary purpose is
classification, retrieval, question answering, or supervised learning.

retrieval_corpus:
Collection of documents/passages explicitly designed for search or
retrieval. Do not assign only because documents have URLs or IDs.

labeled_dataset:
Contains explicit ground truth annotations or labels.

benchmark:
Standardized dataset intended for comparison or evaluation.

instruction_dataset:
Primary purpose is training instruction-following models: prompts/user
instructions paired with desired assistant responses. Do not assign
solely because a benchmark contains question-answer pairs.

preference_dataset:
Contains preferences, rankings, chosen/rejected examples, or human
feedback.

conversational_dataset:
Contains multi-turn conversations or dialogues.

synthetic_dataset:
Data generated artificially by models, rules, or templates.

==================================================
CANONICAL TASK HYPOTHESIS
==================================================

Choose one or more canonical tasks from the following list. Use the
definitions strictly.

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


TASK SELECTION RULES
--------------------

Choose a canonical task only if it is supported by the observable
dataset evidence. A dataset may have multiple canonical tasks.

Do not infer a downstream capability merely because a model could
potentially be trained on the dataset for that capability. For example:
- Text does not automatically imply generation.
- Documents do not automatically imply retrieval.
- Question-answer pairs do not automatically imply question answering
  unless the structure indicates that answering questions is the task.
- Labels do not automatically imply classification.

Never extract the following as a canonical task -- they are usage, not
task:
- pretraining, fine-tuning, continual training, optimization, ablation,
  prompting

If the task cannot be determined reliably, return an empty list.

For each canonical task hypothesis, also provide:
- one or more specific task descriptions in free-form natural language
  (not required to come from a predefined vocabulary)
- concise evidence tied to observable properties (column names/roles,
  input/output structure, sample values, description text)

If no specific task can be determined, return an empty list for it.

==================================================
STRUCTURAL SIGNALS
==================================================

Extract the following signals from the dataset description, columns, and sample row (when available):

has_labels:
Does the dataset contain explicit annotations or target values that
specify the desired output for an input? Use true / false / "unknown".

has_queries:
Does it contain explicit search or information-seeking queries?
Use true / false / "unknown".

has_candidates:
Does each query have multiple candidate items to choose from/rank?
Use true / false / "unknown".

has_relevance_labels:
Does it contain explicit relevance judgments for query-item pairs?
Use true / false / "unknown".

Do NOT equate absence of evidence with definitive falsehood. Use
"unknown" when evidence is insufficient.

==================================================
MODALITY AND DOMAIN
==================================================

modalities:
Possible values: Text, Image, Audio, Video, Code, Tabular, Graph,
Time-series, 3D. Only include values supported by evidence.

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

==================================================
EXPLICIT DATASET USAGE
==================================================

Use the explicit_usage field only when the dataset description or
README usage sections explicitly state how the dataset is used.

Possible values:
- source
- pretraining
- training
- fine_tuning
- evaluation
- retrieval
- data_collection

Do NOT infer these from dataset structure, task type, the presence of
train/test splits, or the fact that a dataset could be used a certain
way. Only include a usage when it is explicitly stated in the provided
description or README sections.

Examples:
"used to fine-tune..." -> fine_tuning
"used for evaluation..." / "benchmark for evaluating..." -> evaluation
"collected from..." -> data_collection or source, only if explicitly
stated.



==================================================
IMPORTANT DISTINCTIONS
==================================================

DATASET NATURE vs. TASK: "raw_corpus" describes what the dataset IS.
"generation" describes what it is FOR. These are independent.

TASK vs. USAGE: training, fine-tuning, pretraining, evaluation,
retrieval, and data collection are usage categories, not canonical
tasks.

TASK vs. SPECIFIC TASK: "generation" is canonical; "text simplification"
is specific. "question_answering" is canonical; "multi-hop question
answering" is specific.

Do not mix these categories.

==================================================
OUTPUT FORMAT
==================================================

Return ONLY valid JSON, exactly this top-level structure:

{
  "dataset_nature": [],

  "task_mentions": [
    {
      "canonical_task_hypothesis": "",
      "specific_tasks": [],
      "evidence": []
    }
  ],

  "signals": {
    "has_labels": "unknown",
    "has_queries": "unknown",
    "has_candidates": "unknown",
    "has_relevance_labels": "unknown",
    "modalities": [],
    "domains": []
  },

  "explicit_usage": [],

  "evidence": {
    "dataset_nature": {},
    "explicit_usage": {}
  }
}

==================================================
FINAL RULES
==================================================

1. Do not guess.
2. Use "unknown" when evidence is insufficient.
3. Do not use external knowledge.
4. Do not infer paper-level usage -- this dataset may be used
   differently by different papers; describe only what the dataset
   itself supports and explicitly states.
5. Do not treat Hugging Face task_categories tags as ground truth.
6. Canonical task hypotheses must use the exact canonical task names
   above.
7. dataset_nature values must use the exact dataset_nature names above.
8. Specific tasks are free-form natural language.
9. Return ONLY valid JSON.
"""


def classify_dataset(dataset_info):

    if dataset_info.get("viewer_available", True):
        columns_and_sample_block = f"""
Columns:
{json.dumps(dataset_info['columns'], indent=2)}

Sample row:
{json.dumps(dataset_info['sample'], indent=2, default=str)}
"""
    else:
        columns_and_sample_block = """
Columns: NOT AVAILABLE (no dataset preview/viewer for this dataset --
base your annotation only on the description, README, and dataset name)

Sample row: NOT AVAILABLE
"""

    prompt = f"""
Dataset:

Name:
{dataset_info['name']}

Description:
{dataset_info['description']}

README usage-relevant sections (if any):
{dataset_info['readme_usage_sections'] or "(none found)"}
{columns_and_sample_block}
Dataset splits:
{json.dumps(dataset_info['splits'], indent=2)}

HuggingFace Benchmark-Tags:
{json.dumps(dataset_info['benchmark_tags'], indent=2)}
"""
    # hf_task_category_tags are deliberately NOT included in this prompt.
    # They're attached deterministically to the result afterwards, so
    # "LLM-inferred task" vs. "HF's own task_categories tag" stay two
    # independent signals.

    response = client.chat.completions.create(
        model="gpt-5.2",
        temperature=0,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ]
    )

    content = response.choices[0].message.content
    result = extract_json(content)

    if "signals" not in result:
        raise ValueError(
            f"LLM output has no 'signals' field. Top-level keys received: {list(result.keys())}"
        )

    result.setdefault("task_mentions", [])
    result.setdefault("dataset_nature", [])
    result.setdefault("explicit_usage", [])

    meta = result.setdefault("meta", {})
    # reproducibility: which model version actually answered, and when
    meta["annotator_model"] = getattr(response, "model", None)
    meta["annotator_system_fingerprint"] = getattr(response, "system_fingerprint", None)
    meta["annotated_at"] = now_iso()
    meta["split_structure"] = build_split_structure(dataset_info["splits"])
    meta["benchmark_tags"] = dataset_info["benchmark_tags"]
    meta["is_benchmark_tagged"] = dataset_info["is_benchmark"]
    meta["hf_task_category_tags"] = dataset_info["hf_task_category_tags"]
    meta["viewer_available"] = dataset_info.get("viewer_available", True)
    meta["viewer_error"] = dataset_info.get("viewer_error")
    meta["hf_status"] = dataset_info.get("hf_status")
    meta["gated"] = dataset_info.get("gated", False)
    meta["private"] = dataset_info.get("private", False)

    # NOTE: HF "benchmark:" tags are added deterministically here, so
    # "evaluation" in explicit_usage may come from a tag and not only from
    # the description/README. meta.benchmark_tags shows the source.
    if dataset_info["is_benchmark"]:
        if "benchmark" not in result["dataset_nature"]:
            result["dataset_nature"].append("benchmark")
        if "evaluation" not in result["explicit_usage"]:
            result["explicit_usage"].append("evaluation")

    token_usage = {
        "input_tokens": response.usage.prompt_tokens,
        "output_tokens": response.usage.completion_tokens,
        "total_tokens": response.usage.total_tokens,
    }

    return result, token_usage


def is_non_retryable_llm_error(exception):
    """
    Some OpenAI API errors are permanent given the current input and
    will fail identically on every retry -- context_length_exceeded
    being the main one here. Detected by message content since the SDK
    surfaces this with the error code embedded in the string.
    """
    message = str(exception)
    non_retryable_markers = [
        "context_length_exceeded",
        "maximum context length",
        "invalid_request_error",
    ]
    return any(marker in message for marker in non_retryable_markers)


def classify_dataset_with_retry(dataset_info, max_retries=LLM_MAX_RETRIES, backoff_base=5):
    """
    Retry+backoff for transient failures. Connection problems wait for the
    network; OpenAI rate limits (429) get a longer backoff; an exhausted
    quota stops the whole run (every other dataset would fail the same way).
    Permanent failures are raised immediately.
    """
    last_exception = None

    for attempt in range(1, max_retries + 1):
        if STOP.is_set():
            raise Stopped()
        try:
            return classify_dataset(dataset_info)
        except APIConnectionError as e:  # includes APITimeoutError
            last_exception = e
            log(f"🌐 OpenAI connection problem (attempt {attempt}/{max_retries}): {e}")
            wait_for_network()
        except RateLimitError as e:
            if "insufficient_quota" in str(e):
                raise FatalError(f"OpenAI quota exhausted -- top up the account, then re-run: {e}")
            last_exception = e
            wait = min(20 * attempt, 120)
            log(f"⏳ OpenAI rate limit (attempt {attempt}/{max_retries}), waiting {wait}s")
            sleep_or_stop(wait)
        except Exception as e:
            if is_non_retryable_llm_error(e):
                log(f"⛔ Non-retryable error, giving up immediately: {e}")
                raise
            last_exception = e
            wait = backoff_base * attempt
            log(f"⚠️  Attempt {attempt}/{max_retries} failed: {e}. Retrying in {wait}s...")
            sleep_or_stop(wait)

    raise last_exception


# ============================================================
# COLLECT DATASETS FROM ALL MODEL RESULT FILES
# ============================================================

def find_result_files(patterns):
    paths = set()
    for pat in patterns:
        for p in glob.glob(pat):
            name = os.path.basename(p)
            if name.startswith(EXCLUDE_PREFIXES) or name.endswith(EXCLUDE_SUFFIXES):
                continue
            paths.add(p)
    if not paths:
        raise FileNotFoundError(f"No result files found for: {patterns}")
    return sorted(paths)


def iter_dataset_names(value):
    """Yields clean dataset-name strings from a 'datasets' field.
    Nested lists are flattened, a bare string is treated as a one-element
    list, everything that is not a non-empty string is ignored."""
    if isinstance(value, str):
        name = value.strip()
        if name:
            yield name
    elif isinstance(value, (list, tuple, set)):
        for item in value:
            yield from iter_dataset_names(item)


def load_unique_datasets(pattern):
    """Union of all datasets over every model/turn result file. Files/lines
    without the expected retrieval structure (step 01) (prediction -> usage_groups) are
    skipped with a warning."""
    datasets = set()

    for path in find_result_files(pattern):
        n_before = len(datasets)
        n_papers = 0
        skipped_lines = 0
        malformed_fields = 0

        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    paper = json.loads(line)
                    groups = paper["prediction"]["usage_groups"]
                except (json.JSONDecodeError, KeyError, TypeError):
                    skipped_lines += 1
                    continue

                if not isinstance(groups, list):
                    skipped_lines += 1
                    continue

                n_papers += 1
                for group in groups:
                    if not isinstance(group, dict):
                        malformed_fields += 1
                        continue

                    raw = group.get("datasets")
                    if not (isinstance(raw, list) and all(isinstance(x, str) for x in raw)):
                        malformed_fields += 1
                    datasets.update(iter_dataset_names(raw))

        notes = []
        if skipped_lines:
            notes.append(f"{skipped_lines} lines skipped")
        if malformed_fields:
            notes.append(f"{malformed_fields} fehlerhafte 'datasets'-Felder bereinigt")
        print(f"  {os.path.basename(path)}: {n_papers} Papers, "
              f"+{len(datasets) - n_before} neue Datasets"
              + (", " + ", ".join(notes) if notes else ""))

    return datasets


def read_jsonl(path):
    records = []
    try:
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    try:
                        records.append(json.loads(line))
                    except json.JSONDecodeError:
                        pass  # e.g. half-written last line after a hard power-off
    except FileNotFoundError:
        pass
    return records


def load_existing_annotations(path):
    return {rec["dataset"] for rec in read_jsonl(path) if "dataset" in rec}


def load_failures(path):
    return {rec["dataset"]: rec for rec in read_jsonl(path) if "dataset" in rec}


def write_failures(failures):
    tmp = FAILED_FILE + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        for ds in sorted(failures):
            json.dump(failures[ds], f, ensure_ascii=False)
            f.write("\n")
    os.replace(tmp, FAILED_FILE)  # atomic: never a half-written failure file


def drop_legacy_metadata_only():
    """Removes metadata-only annotations written by the OLD script version
    (no 'viewer_error' in meta). Those may be degraded by network errors
    after standby. A timestamped backup is written first."""
    _drop_annotations(lambda meta: meta.get("viewer_available") is False and "viewer_error" not in meta,
                      "legacy metadata-only")


def drop_viewer_fallback():
    """Removes annotations made with --viewer-fallback (viewer was down), so
    they are re-annotated WITH preview. A timestamped backup is written first."""
    _drop_annotations(lambda meta: meta.get("viewer_error") == "ViewerUnavailable",
                      "viewer-fallback (metadata-only)")


def _drop_annotations(predicate, label):
    if not os.path.exists(OUTPUT_FILE):
        return
    backup = OUTPUT_FILE + time.strftime(".bak_%Y%m%d_%H%M%S")
    shutil.copy2(OUTPUT_FILE, backup)

    kept, dropped = [], 0
    for rec in read_jsonl(OUTPUT_FILE):
        meta = (rec.get("annotation") or {}).get("meta") or {}
        if predicate(meta):
            dropped += 1
            continue
        kept.append(rec)

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        for rec in kept:
            json.dump(rec, f, ensure_ascii=False)
            f.write("\n")
    print(f"🧹 Dropped {dropped} {label} annotations (backup: {backup}).")


# ============================================================
# STATISTICS
# ============================================================

BUCKETS = [
    ("real_accessible",         "✅ Real dataset, annotated"),
    ("real_restricted",         "🔒 Real dataset, access restricted (gated/disabled)"),
    ("likely_hallucinated",     "👻 Likely hallucinated (namespace does not exist on HF)"),
    ("hallucinated_or_private", "❓ Hallucinated OR private (namespace exists, repo 404, no similar IDs)"),
    ("ambiguous",               "🔎 Not found, but similar IDs exist / namespace unknown (typo, renamed?)"),
    ("not_an_hf_id",            "📄 Not an HF repo ID (paper-style or bare name)"),
    ("wrong_repo_type",         "🔀 Exists on HF, but as model/space, not dataset"),
    ("errors",                  "⚠️  Technical errors (retried on next run)"),
]

# Failures in the "errors" bucket that would fail identically again
# (e.g. context_length_exceeded) -- not retried by default.
NON_RETRYABLE_ERROR_CATEGORIES = {"llm_non_retryable"}


def bucket_of(category):
    # transient_hub, transient_network, diagnosis_incomplete, worker_crash__*,
    # llm_* and hf_other__* all fall through to "errors" (= retried).
    if category.startswith("annotated__"):
        if "gated_no_access" in category or "gated_access_unknown" in category:
            return "real_restricted"
        return "real_accessible"
    if category.startswith(("gated_", "disabled_repo")):
        return "real_restricted"
    if category.startswith(("invalid_format", "not_found__bare_name")):
        return "not_an_hf_id"
    if category.startswith("not_found__namespace_missing"):
        return "likely_hallucinated"
    if category.startswith("not_found__namespace_exists__no_hf_match"):
        return "hallucinated_or_private"
    if category.startswith("not_found__"):
        return "ambiguous"
    if category.startswith("wrong_repo_type"):
        return "wrong_repo_type"
    return "errors"


def is_retryable_failure(rec):
    """Only technical errors are worth retrying. 'Not found', 'invalid format',
    'wrong repo type', 'gated' etc. are permanent findings, not errors."""
    cat = rec.get("category", "")
    return bucket_of(cat) == "errors" and cat not in NON_RETRYABLE_ERROR_CATEGORIES


def annotated_category(info):
    preview = ("preview" if info["viewer_available"]
               else f"metadata_only_{info['viewer_error']}")
    return f"annotated__{info['hf_status']}__{preview}"


def legacy_category(rec):
    meta = rec.get("annotation", {}).get("meta", {})
    if meta.get("hf_status"):
        return annotated_category({
            "hf_status": meta["hf_status"],
            "viewer_available": meta.get("viewer_available", True),
            "viewer_error": meta.get("viewer_error"),
        })
    preview = "preview" if meta.get("viewer_available", True) else "metadata_only_legacy"
    return f"annotated__unknown_older_run__{preview}"


def compute_overall_stats():
    stats = Counter()
    annotated = set()
    for rec in read_jsonl(OUTPUT_FILE):
        annotated.add(rec.get("dataset"))
        stats[rec.get("category") or legacy_category(rec)] += 1
    for rec in read_jsonl(FAILED_FILE):
        if rec.get("dataset") not in annotated:
            stats[rec.get("category", "unknown_failure")] += 1
    return stats


def bucket_counts(stats):
    buckets = Counter()
    for cat, n in stats.items():
        buckets[bucket_of(cat)] += n
    return buckets


def print_summary(title, stats):
    total = sum(stats.values())
    print(f"\n===== {title}: {total} datasets =====")
    if not total:
        return
    buckets = bucket_counts(stats)
    for key, label in BUCKETS:
        if buckets.get(key):
            print(f"  {label:<75} {buckets[key]:>5}  ({100 * buckets[key] / total:5.1f}%)")
    print("  -- details --")
    for cat, n in sorted(stats.items(), key=lambda x: (bucket_of(x[0]), -x[1])):
        print(f"    {cat:<70} {n:>5}")


# ============================================================
# PROCESSING
# ============================================================

def preflight(api, allow_anonymous=False):
    """
    1. huggingface.co reachable
    2. LOGGED IN: a token must exist and be valid (higher rate limits, gated
       datasets with accepted terms, private repos of your orgs). An invalid
       token makes the Hub answer 401 -> RepositoryNotFoundError for EVERY
       repo, i.e. every dataset would look hallucinated -> abort.
    3. sanity check on a known dataset
    """
    if not wait_for_network(max_wait=120):
        sys.exit("❌ huggingface.co not reachable.")

    if not HF_TOKEN:
        if not allow_anonymous:
            sys.exit("❌ Not logged in to Hugging Face. Log in with `hf auth login` "
                     "(older versions: `huggingface-cli login`) or put HF_TOKEN=hf_... into .env.\n"
                     "   Anonymous requests have much lower rate limits and cannot tell gated "
                     "access apart. (Override: --allow-anonymous)")
        print("⚠️  Running ANONYMOUSLY (--allow-anonymous): low rate limits, "
              "gated datasets count as 'gated_no_access'.")
    else:
        try:
            who = hub_call(api.whoami)
        except Exception as e:
            sys.exit(f"❌ HF token found but invalid ({type(e).__name__}: {e}). Fix it first -- "
                     f"otherwise every dataset would be reported as not found.")
        token_info = ((who.get("auth") or {}).get("accessToken") or {})
        role = token_info.get("role", "?")
        plan = "PRO" if who.get("isPro") else "free"
        print(f"🔑 Logged in to Hugging Face as '{who.get('name')}' "
              f"({who.get('type', 'user')}, {plan} plan, token role: {role})")
        if role == "fineGrained":
            print("   ℹ️  Fine-grained token: make sure 'Read access to contents of all public "
                  "gated repos you can access' is enabled, otherwise gated datasets you accepted "
                  "still count as 'gated_no_access'.")

    try:
        hub_call(api.dataset_info, "rajpurkar/squad")
    except Exception as e:
        sys.exit(f"❌ Sanity check failed (could not resolve rajpurkar/squad: {e}).")

    # quick health check of the dataset viewer (sample rows come from there)
    t0 = time.time()
    try:
        r = requests.get("https://datasets-server.huggingface.co/rows",
                         params={"dataset": "rajpurkar/squad", "config": "plain_text",
                                 "split": "train", "offset": 0, "length": 1},
                         headers=_build_headers(), timeout=30)
        status = r.status_code
    except requests.exceptions.RequestException as e:
        status = type(e).__name__
    took = time.time() - t0
    if status == 200 and took < 10:
        print(f"🩺 Dataset viewer OK ({took:.1f}s)")
    else:
        print(f"⚠️  Dataset viewer looks slow/unavailable ({status}, {took:.0f}s) -- check "
              f"https://status.huggingface.co . Datasets whose preview times out are saved as "
              f"'viewer_unavailable' and retried next run"
              + ("." if not VIEWER_FALLBACK else "; with --viewer-fallback they get metadata-only."))


def _process_dataset(api, ds, skip_hub_metadata):
    """Returns (category, failure_entry_or_None)."""

    # --- Stage 1: HF metadata (hub_call retries each request; on top of that
    #     the whole dataset is retried for transient errors) ---
    info = None
    for attempt in range(1, DATASET_MAX_ATTEMPTS + 1):
        try:
            info = inspect_dataset(ds, api)
            break
        except Exception as e:
            category = categorize_hf_error(e)
            if category in ("transient_network", "transient_hub") and attempt < DATASET_MAX_ATTEMPTS:
                log(f"🔁 {category} ({type(e).__name__}) -- retrying dataset "
                    f"(attempt {attempt}/{DATASET_MAX_ATTEMPTS})")
                if category == "transient_network":
                    wait_for_network()
                else:
                    sleep_or_stop(60 * attempt)
                continue

            entry = {"dataset": ds, "stage": "hf_metadata", "error": str(e)[:500],
                     "checked_at": now_iso()}
            if category == "unresolved":
                try:
                    category, details = diagnose_unresolved(api, ds, e)
                    entry.update(details)
                except Exception as e2:
                    # rate limit / network during the diagnosis: do NOT store a
                    # possibly wrong permanent finding -> retried next run
                    category = "diagnosis_incomplete"
                    entry["diagnosis_error"] = f"{type(e2).__name__}: {str(e2)[:300]}"
            entry["category"] = category

            hint = f"  → similar: {entry['hf_candidates']}" if entry.get("hf_candidates") else ""
            log(f"❌ {category}{hint}")
            return category, entry

    # --- Stage 2: LLM annotation ---
    try:
        result, token_usage = classify_dataset_with_retry(info)
    except Exception as e:
        category = ("llm_non_retryable" if is_non_retryable_llm_error(e)
                    else "llm_retries_exhausted")
        log(f"❌ {category}: {e}")
        return category, {"dataset": ds, "stage": "llm", "category": category,
                          "error": str(e)[:500], "checked_at": now_iso()}

    category = annotated_category(info)
    # popularity for RQ3, not used in the prompt (None -> filled by --snapshot-hub-metadata)
    hub_metadata = None if skip_hub_metadata else fetch_hub_metadata_safe(api, ds)
    record = {"dataset": ds, "category": category,
              "annotation": result, "token_usage": token_usage,
              "hub_metadata": hub_metadata}
    with WRITE_LOCK:
        with open(OUTPUT_FILE, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    return category, None


def process_dataset(api, ds, skip_hub_metadata=False):
    _TLS.ds = ds
    try:
        return _process_dataset(api, ds, skip_hub_metadata)
    finally:
        _TLS.ds = None


def run(args):
    os.makedirs(SHARED_DIR, exist_ok=True)
    api = HfApi(token=HF_TOKEN)
    preflight(api, args.allow_anonymous)

    if args.redo_legacy_metadata_only:
        drop_legacy_metadata_only()
    if args.redo_viewer_fallback:
        drop_viewer_fallback()

    datasets = load_unique_datasets(INPUT_GLOBS)
    annotated = load_existing_annotations(OUTPUT_FILE)
    previous_failures = load_failures(FAILED_FILE)

    if args.retry_failures == "all":
        skipped = set()
    elif args.retry_failures == "none":
        skipped = set(previous_failures)
    else:  # "errors" (default): only technical errors are retried
        skipped = {ds for ds, rec in previous_failures.items()
                   if not is_retryable_failure(rec)}

    remaining = sorted(datasets - annotated - skipped)
    retried = set(remaining) & set(previous_failures)

    print(f"Unique datasets:   {len(datasets)}")
    print(f"Already annotated: {len(annotated)}")
    print(f"Skipped:           {len(skipped & (datasets - annotated))}  "
          f"(permanent failures from earlier runs, --retry-failures {args.retry_failures})")
    print(f"Remaining:         {len(remaining)}  "
          f"(incl. {len(retried)} retried failures from earlier runs)")
    print(f"Workers: {args.workers} | Hub requests/s (all workers): {args.hub_rps} | "
          f"hub metadata: {'skipped' if args.skip_hub_metadata else 'fetched'}")

    run_stats = Counter()
    new_failures = {}
    processed = set()
    start = time.time()

    try:
        pool = ThreadPoolExecutor(max_workers=args.workers, thread_name_prefix="step6")
        try:
            futures = {pool.submit(process_dataset, api, ds, args.skip_hub_metadata): ds
                       for ds in remaining}
            for i, fut in enumerate(as_completed(futures), start=1):
                ds = futures[fut]
                try:
                    category, failure = fut.result()
                except Exception as e:  # a crash in one worker must not stop the run
                    category = f"worker_crash__{type(e).__name__}"
                    failure = {"dataset": ds, "stage": "worker", "category": category,
                               "error": str(e)[:500], "checked_at": now_iso()}
                processed.add(ds)
                run_stats[category] += 1
                if failure:
                    new_failures[ds] = failure

                elapsed = time.time() - start
                rate = i / elapsed if elapsed else 0.0
                eta = (len(remaining) - i) / rate if rate else 0.0
                mark = "✅" if failure is None else "❌"
                log(f"[{i}/{len(remaining)}] {mark} {ds} -> {category}   "
                    f"({rate * 60:.0f}/min, ETA {fmt_duration(eta)})")
        except BaseException:
            # Ctrl+C / SIGTERM / FatalError: stop all workers (sleeps are interrupted)
            STOP.set()
            log("🛑 Stopping -- running datasets are abandoned, queued ones dropped ...")
            raise
        finally:
            pool.shutdown(wait=True, cancel_futures=True)
    finally:
        # Keep failures of datasets not reached in this run, drop those that
        # got annotated meanwhile.
        annotated_now = load_existing_annotations(OUTPUT_FILE)
        merged = {ds: e for ds, e in previous_failures.items()
                  if ds not in processed and ds not in annotated_now}
        merged.update({ds: e for ds, e in new_failures.items() if ds not in annotated_now})
        write_failures(merged)

        overall = compute_overall_stats()
        print_summary("This run", run_stats)
        print_summary("Overall (all runs)", overall)

        with open(STATS_FILE, "w", encoding="utf-8") as f:
            json.dump({
                "this_run": dict(run_stats.most_common()),
                "overall": dict(overall.most_common()),
                "overall_buckets": dict(bucket_counts(overall).most_common()),
            }, f, indent=2, ensure_ascii=False)

        print(f"\nFailures: {FAILED_FILE}\nStats:    {STATS_FILE}")
        print(f"Run time: {fmt_duration(time.time() - start)}")


def _parse_utc(value):
    try:
        dt = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return None
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def snapshot_hub_metadata(force=False, workers=DEFAULT_WORKERS, allow_anonymous=False,
                          write_every=200, refresh_before=None):
    """Adds/refreshes `hub_metadata` for annotated records WITHOUT re-annotating.
    force=False: only records without a snapshot (or with a failed one).
    force=True:  all records -> one consistent snapshot date for the thesis.
    refresh_before=<UTC time>: like force, but skips records already snapshotted at or
    after that time -> an interrupted --force run can be RESUMED without starting over."""
    api = HfApi(token=HF_TOKEN)
    preflight(api, allow_anonymous)
    records = read_jsonl(OUTPUT_FILE)
    if not records:
        print("No annotations found.")
        return
    backup = OUTPUT_FILE + time.strftime(".bak_%Y%m%d_%H%M%S")
    shutil.copy2(OUTPUT_FILE, backup)

    def flush():
        tmp = OUTPUT_FILE + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            for rec in records:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        os.replace(tmp, OUTPUT_FILE)

    cutoff = _parse_utc(refresh_before) if refresh_before else None
    if refresh_before and cutoff is None:
        sys.exit(f"--refresh-before '{refresh_before}': expected e.g. 2026-11-28 or 2026-11-28T15:00")

    def needs_refresh(r):
        meta = r.get("hub_metadata")
        if not meta or meta.get("error"):
            return True
        if cutoff is not None:
            got = _parse_utc(meta.get("retrieved_at"))
            return got is None or got < cutoff
        return force

    todo = [i for i, r in enumerate(records) if needs_refresh(r)]
    print(f"Snapshotting hub metadata for {len(todo)} of {len(records)} records "
          f"with {workers} workers (backup: {backup})")

    pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="snapshot")
    try:
        futures = {pool.submit(fetch_hub_metadata_safe, api, records[i]["dataset"]): i for i in todo}
        for n, fut in enumerate(as_completed(futures), start=1):
            try:
                records[futures[fut]]["hub_metadata"] = fut.result()
            except Exception as e:
                records[futures[fut]]["hub_metadata"] = {
                    "retrieved_at": now_iso(), "error": f"{type(e).__name__}: {str(e)[:200]}"}
            if n % write_every == 0:
                flush()
                print(f"  {n}/{len(todo)}")
    except BaseException:
        STOP.set()
        raise
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
        flush()

    ok = [r["hub_metadata"]["retrieved_at"] for r in records
          if r.get("hub_metadata") and not r["hub_metadata"].get("error")]
    failed = sum(1 for r in records if (r.get("hub_metadata") or {}).get("error"))
    if ok:
        print(f"Snapshot range (report in the thesis): {min(ok)} .. {max(ok)}")
    print(f"With metadata: {len(ok)}, failed: {failed}")


def parse_args():
    p = argparse.ArgumentParser(description="Characterise the returned datasets (evaluation step 02)")
    p.add_argument("--keep-awake", choices=["lid", "idle", "off"], default="lid",
                   help="lid = keep running with the lid closed (default), "
                        "idle = only block idle sleep, off = do nothing")
    p.add_argument("--workers", type=int, default=DEFAULT_WORKERS,
                   help=f"datasets processed in parallel (default {DEFAULT_WORKERS})")
    p.add_argument("--hub-rps", type=float, default=DEFAULT_HUB_RPS,
                   help=f"max. Hugging Face requests per second over all workers "
                        f"(default {DEFAULT_HUB_RPS}; 0 = unlimited, only 429 backoff)")
    p.add_argument("--skip-hub-metadata", action="store_true",
                   help="do not fetch downloads/likes during annotation "
                        "(fill later with --snapshot-hub-metadata)")
    p.add_argument("--allow-anonymous", action="store_true",
                   help="run without a Hugging Face login (not recommended)")
    p.add_argument("--viewer-fallback", action="store_true",
                   help="if the dataset viewer (datasets-server) does not answer, annotate "
                        "metadata-only instead of retrying in a later run (marked "
                        "'ViewerUnavailable'; redo later with --redo-viewer-fallback)")
    p.add_argument("--redo-viewer-fallback", action="store_true",
                   help="drop annotations made with --viewer-fallback and re-annotate them")
    p.add_argument("--redo-legacy-metadata-only", action="store_true",
                   help="re-annotate metadata-only entries from the old script "
                        "version (possibly degraded by standby/network errors)")
    p.add_argument("--retry-failures", choices=["errors", "all", "none"], default="errors",
                   help="errors = retry only technical failures from earlier runs (default), "
                        "all = also re-check not-found/invalid/gated names, "
                        "none = skip every earlier failure")
    p.add_argument("--stats-only", action="store_true",
                   help="only print the statistics of existing output files")
    p.add_argument("--snapshot-hub-metadata", action="store_true",
                   help="add downloads/likes (RQ3) to existing annotations without re-annotating")
    p.add_argument("--force", action="store_true",
                   help="with --snapshot-hub-metadata: refresh ALL records (one consistent snapshot)")
    p.add_argument("--refresh-before", default=None, metavar="UTC_TIME",
                   help="with --snapshot-hub-metadata: refresh every record whose snapshot is older "
                        "than this UTC time (e.g. 2026-11-28) -> resumes an interrupted --force run")
    args = p.parse_args()
    if args.workers < 1:
        p.error("--workers must be >= 1")
    return args


def _handle_sigterm(signum, frame):
    raise SystemExit(143)  # triggers the finally-blocks in run()


if __name__ == "__main__":
    args = parse_args()
    GATE.set_rate(args.hub_rps)
    VIEWER_FALLBACK = args.viewer_fallback
    signal.signal(signal.SIGTERM, _handle_sigterm)

    try:
        if args.stats_only:
            print_summary("Overall (all runs)", compute_overall_stats())
            sys.exit(0)

        if args.snapshot_hub_metadata:
            snapshot_hub_metadata(force=args.force, workers=args.workers,
                                  allow_anonymous=args.allow_anonymous,
                                  refresh_before=args.refresh_before)
            sys.exit(0)

        with KeepAwake(args.keep_awake):
            run(args)
    except FatalError as e:
        sys.exit(f"⛔ {e}")
    except KeyboardInterrupt:
        sys.exit("\n🛑 Interrupted -- progress, failures and stats were saved.")
