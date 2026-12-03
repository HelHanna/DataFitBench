"""
Benchmark construction, step 01: fetch papers from Hugging Face Daily Papers.

Downloads the Daily Papers listing (optionally for one date, ISO week or month) and
writes one JSON line per paper with id, title, abstract, the date of the first arXiv
version (published_date) and the date on which the paper appeared in Daily Papers
(daily_date). The resulting file is the paper pool from which the benchmark papers
are drawn (02_select_papers.py).

Optionally, --dates-file writes {paper_id: published_date}; this file is used by the
knowledge-cutoff analysis (benchmark_evaluation/08_analyse_research_questions.py).

Output: paper_pool.jsonl

Usage
  python benchmark_construction/01_fetch_daily_papers.py
  python benchmark_construction/01_fetch_daily_papers.py --month 2025-03 --dates-file paper_dates.json
"""

import os
import json
import argparse
from huggingface_hub import HfApi


def iso_date(dt):
    """datetime -> 'YYYY-MM-DD' (None stays None)."""
    return dt.date().isoformat() if dt else None


def in_range(date_str, after=None, before=None):
    """True if date_str lies in [after, before). Papers without date are dropped
    as soon as a filter is set, because they cannot be placed in time."""
    if after is None and before is None:
        return True
    if date_str is None:
        return False
    if after is not None and date_str < after:
        return False
    if before is not None and date_str >= before:
        return False
    return True


def get_daily_papers(
    output_file,
    date=None,
    week=None,
    month=None,
    limit=100,
    max_pages=None,
    published_after=None,
    published_before=None,
    dates_file=None,
):
    api = HfApi()

    papers = []
    page = 0

    while True:
        print(f"Fetching page {page}...")

        batch = list(
            api.list_daily_papers(
                date=date,
                week=week,
                month=month,
                p=page,
                limit=limit,
                sort="publishedAt",
                token=False
            )
        )

        if not batch:
            break

        papers.extend(batch)

        print(f"  Retrieved {len(batch)} papers")

        # Stop if a maximum number of pages was specified
        if max_pages is not None and page + 1 >= max_pages:
            break

        # If fewer than the requested limit were returned,
        # we have probably reached the end.
        if len(batch) < limit:
            break

        page += 1

    print(f"\nTotal papers retrieved: {len(papers)}")

    # ---- dates + optional filter ----
    # published_date: arXiv publication date (first version) -> used for the
    #                 knowledge-cutoff analysis (RQ4) and for filtering
    # daily_date:     date the paper appeared in Hugging Face Daily Papers
    records, seen, n_no_date, n_filtered = [], set(), 0, 0
    for paper in papers:
        if paper.id in seen:  # the same paper can appear on several pages/days
            continue
        seen.add(paper.id)

        published = iso_date(paper.published_at)
        if published is None:
            n_no_date += 1
        if not in_range(published, published_after, published_before):
            n_filtered += 1
            continue

        records.append({
            "id": paper.id,
            "title": paper.title,
            "abstract": paper.summary,
            "published_date": published,
            "daily_date": iso_date(paper.submitted_at),
        })

    with open(output_file, "w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(f"Papers without publication date: {n_no_date}")
    if published_after or published_before:
        print(f"Filter published in [{published_after or '-inf'}, {published_before or '+inf'}): "
              f"{n_filtered} papers removed")
    print(f"Saved {len(records)} papers to: {output_file}")

    # ---- {paper_id: date} for the knowledge-cutoff analysis (RQ4), merged into an existing file ----
    if dates_file:
        dates = {}
        if os.path.exists(dates_file):
            with open(dates_file, "r", encoding="utf-8") as f:
                dates = json.load(f)
        dates.update({r["id"]: r["published_date"] for r in records if r["published_date"]})
        with open(dates_file, "w", encoding="utf-8") as f:
            json.dump(dates, f, indent=1, sort_keys=True)
        print(f"Publication dates written to: {dates_file} ({len(dates)} papers)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Download Hugging Face Daily Papers as JSONL (with publication dates)."
    )

    parser.add_argument(
        "output", nargs="?", default="paper_pool.jsonl",
        help="Output JSONL file (default: paper_pool.jsonl)"
    )

    parser.add_argument(
        "--date",
        help="Specific date, e.g. 2026-09-13"
    )

    parser.add_argument(
        "--week",
        help="Specific ISO week, e.g. 2026-W37"
    )

    parser.add_argument(
        "--month",
        help="Specific month, e.g. 2026-09"
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=100,
        help="Number of papers per API request (default: 100)"
    )

    parser.add_argument(
        "--max-pages",
        type=int,
        default=None,
        help="Maximum number of pages to retrieve"
    )

    parser.add_argument(
        "--published-after",
        help="Keep only papers published on or after this date (YYYY-MM-DD)"
    )

    parser.add_argument(
        "--published-before",
        help="Keep only papers published BEFORE this date (YYYY-MM-DD, exclusive)"
    )

    parser.add_argument(
        "--dates-file",
        help="Also write {paper_id: published_date} to this JSON file "
             "(merged if it exists), e.g. paper_dates.json for the knowledge-cutoff analysis"
    )

    args = parser.parse_args()

    get_daily_papers(
        output_file=args.output,
        date=args.date,
        week=args.week,
        month=args.month,
        limit=args.limit,
        max_pages=args.max_pages,
        published_after=args.published_after,
        published_before=args.published_before,
        dates_file=args.dates_file,
    )
