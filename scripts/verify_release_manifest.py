#!/usr/bin/env python3
"""Re-hash every released file against release-manifest.json. Exit 1 on any drift.

    python scripts/verify_release_manifest.py

Auditors: also confirm the manifest you verified is the one that was signed and anchored —
compare the printed canonical digest against the anchored payload. Stdlib only.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_release_manifest import collect_subjects, ROOT, MANIFEST_NAME  # noqa: E402


def main() -> int:
    mf = ROOT / MANIFEST_NAME
    if not mf.exists():
        print(f"no {MANIFEST_NAME} — run scripts/make_release_manifest.py first", file=sys.stderr)
        return 1
    manifest = json.loads(mf.read_text())
    canon = json.dumps(manifest, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
    print(f"manifest sha256:{hashlib.sha256(canon).hexdigest()}")
    problems = []
    have = {s["name"]: s for s in collect_subjects()}
    for subj in manifest.get("subject", []):
        cur = have.pop(subj["name"], None)
        if cur is None:
            problems.append(f"missing: {subj['name']}")
        elif cur["digest"]["sha256"] != subj["digest"]["sha256"]:
            problems.append(f"digest mismatch: {subj['name']}")
    for extra in have:
        problems.append(f"not in manifest: {extra}")
    if problems:
        print("FAIL")
        for p in problems:
            print(f"  {p}")
        return 1
    print(f"ok — {len(manifest.get('subject', []))} subjects verified")
    return 0


if __name__ == "__main__":
    sys.exit(main())
