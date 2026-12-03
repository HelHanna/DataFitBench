"""
Benchmark construction, step 03: extract the dataset-relevant sections of each paper.

Downloads the HTML version of every paper from ar5iv (cached in ar5iv_cache/) and keeps
only the sections that are likely to describe the datasets the paper uses:
  * sections such as Related Work, Background, Limitations, References or Ethics are
    always excluded;
  * every other section gets a rule-based dataset-evidence score from its own text
    (dataset terms, usage phrases such as "we evaluate on", dataset-like names); a
    heading that matches e.g. Experiments, Evaluation or Datasets adds a bonus, and the
    section is kept if the score reaches the threshold;
  * appendix sections are only considered if their own heading is dataset-specific
    (e.g. "Datasets", "Evaluation setup", "Training details").
The text of a section excludes its subsections, so no text is used twice.

Papers without an ar5iv version are stored as null; they cannot be annotated and are
skipped by the following steps (reserve_papers.jsonl of step 02 lists replacements).

Input:  papers_to_annotate.jsonl
Output: paper_sections.json   {paper_id: {section path: text}}  (input of steps 04, 05)
        paper_section_headers.json  {paper_id: [section paths]}
The script can be stopped and restarted: papers already processed are skipped.
"""
import re
import os
import json
import requests
from bs4 import BeautifulSoup

# ============================================================
# CONFIG
# ============================================================

INPUT_PAPERS_FILE = "papers_to_annotate.jsonl"   # papers to annotate (output of step 02)
SECTIONS_FOUND_FILE = "paper_section_headers.json"
SECTIONS_TEXT_FILE = "paper_sections.json"
AR5IV_CACHE_DIR = "ar5iv_cache"

BATCH_LIMIT = 500
CHECKPOINT_INTERVAL = 1  # save after every N newly-processed papers

# A section is included only if its evidence score clears this bar.
DATASET_EVIDENCE_THRESHOLD = 2

# If a section's heading (or an ancestor's) matches TARGET_PATTERNS,
# this bonus is added to its evidence score before comparing against
# the threshold. Applies to non-appendix sections only -- appendix
# sections are gated by APPENDIX_TARGET_PATTERNS instead (see below).
HEADING_MATCH_BONUS = 1


# ============================================================
# HEADING CLASSIFICATION
# ============================================================

TARGET_PATTERNS = {
    "abstract":       r"\babstract\b",
    "method": (
        r"\b(methods?|methodology|approach(?:es)?|"
        r"model architecture|proposed (?:method|model|approach|framework))\b"
    ),
    "experiment":     r"\bexperiment(?:s|al)?\b",
    "evaluation":     r"\b(?:evaluat\w*|benchmark\w*)\b",
    "results":        r"\bresults?\b",
    "training":       r"\btrain\w*\b",
    "testing":        r"\btest\w*\b",
    "implementation": r"\bimplementation\w*\b",
    "dataset":        r"\bdata(?:\s?sets?)?\b",
    "corpus":         r"\bcorpus\b|\bcorpora\b",
    "pretraining":    r"\bpre[- ]?train\w*\b",
    "finetuning":     r"\bfine[- ]?tun\w*\b",
    "setup":          r"\bsetup\b",
    "robustness":     r"\brobustness\b",
    "security":       r"\bsecurity\b",
}

# Sections that should never be used, regardless of any dataset
# evidence found in their text, and regardless of whether they sit
# in the main body or an appendix.
EXCLUDED_PATTERNS = [
    r"\brelated work\b",
    r"\bbackground\b",
    r"\bliterature review\b",
    r"\backnowledg(e)?ments?\b",
    r"\blimitations?\b",
    r"\bfuture work\b",
    r"\breferences?\b",
    r"\bbibliograph(y|ies)\b",
    r"\bconclusion\b",
    r"\bdiscussion\b",
    r"\bethical considerations?\b",
    r"\bethics statement\b",
    r"\bbroader impact(s)?\b",
    r"\bcopyright\b",
    r"\bfair use\b",
]

APPENDIX_PATTERN = r"^appendix\b"

# Stricter set used ONLY to decide whether an appendix section's own
# heading is dataset-specific enough to be worth scanning its text at
# all. This keeps appendix inclusion narrow (evaluation-setup blocks,
# per-dataset configs, dataset assets) rather than pulling in anything
# under "Appendix" that happens to mention a target keyword once.
APPENDIX_TARGET_PATTERNS = {
    "dataset":          r"\bdata(?:\s?sets?)?\b",
    "corpus":           r"\bcorpus\b|\bcorpora\b",
    "benchmark":        r"\bbenchmark\w*\b",
    "evaluation_setup": r"\bevaluation setup\b",
    "experiment_setup": r"\bexperiment(?:al)? (?:setup|details?)\b",
    "training_setup":   r"\btraining (?:setup|details?|settings?)\b",
    "fine_tuning":      r"\bfine[- ]?tun\w*\b",
    "pretraining":      r"\bpre[- ]?train\w*\b",
}


def clean_heading_text(text):
    text = text.strip()
    text = re.sub(r"^[\dIVXivx]+[\.\)]?(\.\d+)*[\.\)]?\s*", "", text)
    return text.strip().lower()


def is_sentence_like(title):
    """Filters out prose-like headings rather than genuine section names."""
    words = title.split()
    if len(words) > 10:
        return True
    if title.endswith((".", "!", "?")) and len(words) > 6:
        return True
    return False


def classify_title(title_cleaned):
    for category, pattern in TARGET_PATTERNS.items():
        if re.search(pattern, title_cleaned, re.I):
            return category
    return None


def classify_appendix_title(title_cleaned):
    """Stricter match used only for a section's OWN heading when it
    sits inside an appendix. Deliberately narrower than TARGET_PATTERNS."""
    for category, pattern in APPENDIX_TARGET_PATTERNS.items():
        if re.search(pattern, title_cleaned, re.I):
            return category
    return None


def is_excluded_title(title_cleaned):
    return any(re.search(p, title_cleaned, re.I) for p in EXCLUDED_PATTERNS)


def is_appendix_title(title_cleaned):
    return bool(re.match(APPENDIX_PATTERN, title_cleaned, re.I))


def classify_heading_chain(titles):
    """
    titles: this section's own heading plus ancestor headings, innermost first.

    Returns a dict:
        {"status": "excluded"} -- never include, regardless of evidence
        {"status": "appendix_target", ...} -- in an appendix, own heading
            matched the strict appendix pattern set; still subject to
            the evidence threshold before final inclusion
        {"status": "appendix_other"} -- in an appendix but own heading
            didn't match the strict set; dropped unconditionally
        {"status": "target"} -- main body, some heading in the chain
            matched TARGET_PATTERNS; gets the heading bonus
        {"status": "none"} -- main body, no heading match; must clear
            the evidence threshold on text alone
    """
    if any(is_excluded_title(t) for t in titles):
        return {"status": "excluded"}

    in_appendix = any(is_appendix_title(t) for t in titles)

    if in_appendix:
        own_title = titles[0] if titles else ""
        if is_sentence_like(own_title):
            return {"status": "appendix_other"}
        if classify_appendix_title(own_title):
            return {"status": "appendix_target"}
        return {"status": "appendix_other"}

    for t in titles:
        if is_sentence_like(t):
            continue
        if classify_title(t):
            return {"status": "target"}

    return {"status": "none"}


# ============================================================
# DATASET EVIDENCE SCORING
# ============================================================

DATASET_PATTERNS = [
    (r"\bdatasets?\b", 2),
    (r"\bcorpora?\b", 2),
    (r"\bbenchmark(?:s)?\b", 2),
    (r"\btraining set\b", 2),
    (r"\btrain(?:ing)? data\b", 2),
    (r"\btest set\b", 2),
    (r"\btest data\b", 2),
    (r"\bvalidation set\b", 2),
    (r"\bvalidation data\b", 2),
    (r"\bevaluation set\b", 2),
    (r"\bevaluation data\b", 2),
    (r"\bdata source\b", 2),
    (r"\bdata sources\b", 2),
    (r"\bdata collection\b", 2),
    (r"\bdata collection process\b", 2),
]

USAGE_PATTERNS = [
    (r"\bwe use\b", 1),
    (r"\bwe utilize\b", 1),
    (r"\bwe leverage\b", 1),
    (r"\bwe employ\b", 1),
    (r"\bwe train on\b", 2),
    (r"\bwe fine[- ]?tune on\b", 2),
    (r"\bwe evaluate on\b", 2),
    (r"\bwe test on\b", 2),
    (r"\bused for training\b", 2),
    (r"\bused for fine[- ]?tuning\b", 2),
    (r"\bused for evaluation\b", 2),
    (r"\bused for testing\b", 2),
    (r"\bfor training\b", 1),
    (r"\bfor fine[- ]?tuning\b", 1),
    (r"\bfor evaluation\b", 1),
    (r"\bfor testing\b", 1),
    (r"\btrained on\b", 2),
    (r"\bfine[- ]?tuned on\b", 2),
    (r"\bevaluated on\b", 2),
    (r"\bevaluated using\b", 2),
    (r"\bevaluated with\b", 2),
    (r"\bevaluated against\b", 2),
    (r"\bevaluated on the\b", 2),
    (r"\bevaluated using the\b", 2),
    (r"\bevaluate on\b", 2),
    (r"\bevaluate using\b", 2),
    (r"\bevaluate with\b", 2),
    (r"\bevaluate against\b", 2),
    (r"\btest on\b", 2),
    (r"\btest using\b", 2),
    (r"\btest with\b", 2),
    (r"\bobtained from\b", 1),
    (r"\bcollected from\b", 1),
    (r"\bderived from\b", 1),
    (r"\bsourced from\b", 1),
]

DATASET_NAME_PATTERNS = [
    r"\b[A-Z][A-Za-z0-9_-]*(?:Dataset|Datasets)\b",
    r"\b[A-Z][A-Za-z0-9_-]*[-_]\d+\b",
    r"\b[A-Z]{2,}[A-Za-z0-9_-]*\d+\b",
]


def dataset_evidence_score(text):
    text_lower = text.lower()
    score = 0
    matched_signals = []

    for pattern, weight in DATASET_PATTERNS:
        if re.search(pattern, text_lower, re.I):
            score += weight
            matched_signals.append(f"dataset_term:{pattern}")

    for pattern, weight in USAGE_PATTERNS:
        if re.search(pattern, text_lower, re.I):
            score += weight
            matched_signals.append(f"usage:{pattern}")

    for pattern in DATASET_NAME_PATTERNS:
        if re.search(pattern, text):
            score += 1
            matched_signals.append(f"dataset_name:{pattern}")

    has_dataset_term = any(re.search(p, text_lower, re.I) for p, _ in DATASET_PATTERNS)
    has_usage_term = any(re.search(p, text_lower, re.I) for p, _ in USAGE_PATTERNS)
    if has_dataset_term and has_usage_term:
        score += 2
        matched_signals.append("combined:dataset+usage")

    return score, matched_signals


# ============================================================
# AR5IV FETCH + CACHE
# ============================================================

def _cache_path(paper_id):
    safe_id = paper_id.replace("/", "_")
    return os.path.join(AR5IV_CACHE_DIR, f"{safe_id}.html")


def fetch_ar5iv_html(paper_id):
    os.makedirs(AR5IV_CACHE_DIR, exist_ok=True)
    cache_path = _cache_path(paper_id)

    if os.path.exists(cache_path):
        with open(cache_path, "r", encoding="utf-8") as f:
            html = f.read()
        return BeautifulSoup(html, "html.parser") if html.strip() else None

    url = f"https://ar5iv.labs.arxiv.org/html/{paper_id}"
    try:
        response = requests.get(
            url, timeout=30,
            headers={"User-Agent": "dataset-taxonomy-research-script/1.0"}
        )
    except requests.exceptions.RequestException as e:
        print(f"    [ar5iv] request failed for {paper_id}: {e}")
        return None

    if response.status_code != 200:
        print(f"    [ar5iv] status {response.status_code} for {paper_id}")
        with open(cache_path, "w", encoding="utf-8") as f:
            f.write("")
        return None

    with open(cache_path, "w", encoding="utf-8") as f:
        f.write(response.text)

    return BeautifulSoup(response.text, "html.parser")


# ============================================================
# SECTION STRUCTURE
# ============================================================

def get_ancestor_titles(section_tag):
    """Own heading first, then ancestors, walking up through parent <section> tags."""
    titles = []
    node = section_tag
    while node is not None:
        heading = node.find(["h1", "h2", "h3", "h4", "h5"], recursive=False)
        if heading:
            titles.append(clean_heading_text(heading.get_text(" ", strip=True)))
        node = node.find_parent("section")
    return titles


def get_own_text(section_tag):
    """
    Text belonging directly to this section, EXCLUDING any text inside a
    nested <section>. Guarantees no two selected sections' text overlaps.
    """
    parts = []
    for child in section_tag.find_all(recursive=False):
        if child.name == "section":
            continue
        text = child.get_text(" ", strip=True)
        if text:
            parts.append(text)
    return " ".join(parts)


# ============================================================
# SECTION EXTRACTION
# ============================================================

def extract_target_sections(paper_id):
    """
    Walks every <section> in the paper and scores each one's OWN text.

    Main body: heading match gives a +HEADING_MATCH_BONUS bonus toward
    DATASET_EVIDENCE_THRESHOLD; still requires clearing the bar on
    combined (evidence + bonus) score.

    Appendix: only scanned at all if the section's OWN heading matches
    the stricter APPENDIX_TARGET_PATTERNS; if so, it gets the same
    heading bonus and must still clear the evidence threshold. Appendix
    sections whose own heading doesn't match are skipped unconditionally
    -- no amount of text evidence rescues them, to keep appendix
    inclusion narrow and title-driven as requested.

    Excluded sections (Related Work, Background, References, Ethics/
    Copyright/Broader Impact, etc.) are always skipped, in the main
    body or in an appendix, regardless of any evidence in their text.

    Returns None if ar5iv is unavailable for this paper.
    """
    soup = fetch_ar5iv_html(paper_id)
    if soup is None:
        return None

    all_sections = soup.find_all("section")
    if not all_sections:
        return None

    results = []

    for section in all_sections:
        chain = get_ancestor_titles(section)  # own heading first, then ancestors
        if not chain:
            continue

        classification = classify_heading_chain(chain)
        status = classification["status"]

        if status in ("excluded", "appendix_other"):
            continue

        own_text = get_own_text(section)
        if not own_text:
            continue

        evidence_score, evidence_signals = dataset_evidence_score(own_text)

        heading_boosted = status in ("target", "appendix_target")
        effective_score = evidence_score + (HEADING_MATCH_BONUS if heading_boosted else 0)

        if effective_score < DATASET_EVIDENCE_THRESHOLD:
            continue

        if status == "appendix_target":
            selection_reason = "appendix_heading+evidence" if evidence_score >= DATASET_EVIDENCE_THRESHOLD else "appendix_heading_boosted"
        elif status == "target" and evidence_score >= DATASET_EVIDENCE_THRESHOLD:
            selection_reason = "heading+dataset_evidence"
        elif status == "target":
            selection_reason = "heading_boosted"
        else:
            selection_reason = "dataset_evidence"

        path = " > ".join(reversed(chain))

        results.append({
            "path": path,
            "text": own_text,
            "selection_reason": selection_reason,
            "dataset_evidence_score": evidence_score,
            "effective_score": effective_score,
            "dataset_evidence_signals": evidence_signals,
        })

    return results


# ============================================================
# PROGRESS PERSISTENCE
# ============================================================

def load_json(filename):
    if os.path.exists(filename):
        with open(filename, "r", encoding="utf-8") as f:
            content = f.read().strip()
            if not content:
                return {}
            try:
                return json.loads(content)
            except json.JSONDecodeError:
                print(f"WARNING: {filename} is corrupted, starting fresh")
                return {}
    return {}


def save_json(data, filename):
    with open(filename, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    with open(INPUT_PAPERS_FILE, "r", encoding="utf-8") as f:
        papers = [json.loads(line) for line in f if line.strip()]

    sections_found_all = load_json(SECTIONS_FOUND_FILE)
    sections_text_all = load_json(SECTIONS_TEXT_FILE)

    print(f"Loaded {len(papers)} papers from {INPUT_PAPERS_FILE}")
    print(f"Already processed: {len(sections_found_all)}")

    processed_since_checkpoint = 0
    reason_counts = {}

    for paper in papers[:BATCH_LIMIT]:
        paper_id = paper.get("paper_id") or paper["id"]

        if paper_id in sections_found_all:
            print(f"[ar5iv] Already available for {paper_id}, skipping.")
            continue

        print(f"\n{'=' * 60}")
        print(f"[ar5iv] Extracting sections for {paper_id}")
        print(f"{'=' * 60}")

        try:
            target_sections = extract_target_sections(paper_id)

            if target_sections is None:
                print(f"[ar5iv] No ar5iv version available for {paper_id}")
                sections_found_all[paper_id] = None
                sections_text_all[paper_id] = None

            elif not target_sections:
                print(f"[ar5iv] ar5iv available but no candidate sections matched for {paper_id}")
                sections_found_all[paper_id] = []
                sections_text_all[paper_id] = {}

            else:
                paths = [sec["path"] for sec in target_sections]
                print(f"[ar5iv] Found {len(paths)} candidate sections:")

                for sec in target_sections:
                    print(f"    - {sec['path']}")
                    print(f"      reason: {sec['selection_reason']}  "
                          f"(evidence={sec['dataset_evidence_score']}, "
                          f"effective={sec['effective_score']})")
                    reason_counts[sec['selection_reason']] = reason_counts.get(sec['selection_reason'], 0) + 1

                sections_found_all[paper_id] = paths
                sections_text_all[paper_id] = {sec["path"]: sec["text"] for sec in target_sections}

            processed_since_checkpoint += 1

            if processed_since_checkpoint >= CHECKPOINT_INTERVAL:
                save_json(sections_found_all, SECTIONS_FOUND_FILE)
                save_json(sections_text_all, SECTIONS_TEXT_FILE)
                print(f"[ar5iv] Checkpoint saved ({SECTIONS_FOUND_FILE}, {SECTIONS_TEXT_FILE})")
                processed_since_checkpoint = 0

        except Exception as e:
            print(f"[ar5iv] ERROR processing {paper_id}: {e}")
            continue

    if processed_since_checkpoint > 0:
        save_json(sections_found_all, SECTIONS_FOUND_FILE)
        save_json(sections_text_all, SECTIONS_TEXT_FILE)
        print("\n[ar5iv] Final checkpoint saved")

    print(f"\n{'=' * 60}")
    print("SUMMARY")
    print(f"{'=' * 60}")

    total = len(sections_found_all)
    unavailable = sum(1 for v in sections_found_all.values() if v is None)
    empty = sum(1 for v in sections_found_all.values() if v == [])
    papers_with_sections = total - unavailable - empty

    print(f"Total papers processed: {total}")
    print(f"  ar5iv unavailable:            {unavailable}")
    print(f"  ar5iv available, 0 sections:  {empty}")
    print(f"  ar5iv available, sections found: {papers_with_sections}")

    print("\nSelection reason breakdown:")
    for reason, count in sorted(reason_counts.items()):
        print(f"  {reason}: {count}")
