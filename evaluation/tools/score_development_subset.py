#!/usr/bin/env python3
"""Resume the development evaluation after Person B approves the 39 frames.

This command refuses unverified labels. It does not run RoadVision and does
not read the held-out test recordings unless the approval gate has passed,
and even then the test split is rejected by the scorer.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parents[1]
sys.path.insert(0, str(TOOLS))

from adjudicate_subset import AdjudicationError, scorable_rows  # noqa: E402
from development_subset_audit import audit_repository, load_manifest  # noqa: E402


def main() -> int:
    issues = audit_repository()
    if issues:
        print("subset audit failed")
        for issue in issues:
            print(issue)
        return 2
    approvals_path = ROOT / "evaluation" / "development_subset_approvals.csv"
    resolved_path = ROOT / "evaluation" / "development_subset_adjudicated.csv"
    if not approvals_path.is_file() or not resolved_path.is_file():
        print("pending: Person B has not approved the 39 frames")
        print("expected", approvals_path)
        print("expected", resolved_path)
        return 2
    manifest = load_manifest()
    approvals = list(csv.DictReader(approvals_path.open()))
    resolved = list(csv.DictReader(resolved_path.open()))
    try:
        rows = scorable_rows(manifest, resolved, approvals)
    except AdjudicationError as exc:
        print(f"pending: {exc}")
        return 2
    print(f"approved objects {len(rows)}")
    print("next: export the CVAT adjudication, align predictions, then call score_tables per recording")
    print("held-out test remains closed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
