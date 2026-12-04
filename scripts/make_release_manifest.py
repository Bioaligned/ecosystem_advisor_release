#!/usr/bin/env python3
"""Content-addressed release manifest for the public ecosystem_advisor release.

    python scripts/make_release_manifest.py            # write release-manifest.json at repo root
    python scripts/verify_release_manifest.py          # re-hash everything against it

Output is an in-toto Statement v1 with predicateType
https://widespread.fyi/predicates/artifact-manifest/v1 (spec: widespread-protocol
spec/artifact-manifest-v1.md): every released file becomes a subject (name + sha256 + bytes),
so the manifest is signable as-is with any DSSE signer and anchorable in a transparency log or
public timestamping service.

What this proves: the exact bytes of every released artifact at signing time — silent mutation
of results, reports or scoring code after anchoring is detectable by anyone.
What this does NOT prove: that the private pre-registration timestamps in README.md are accurate.
Nothing can prove that retroactively; it prevents silent mutation going forward only, and future
gates should anchor their pre-registration commitments BEFORE generation (see merkle_commit.py).

Stdlib only.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STATEMENT = "https://in-toto.io/Statement/v1"
PREDICATE = "https://widespread.fyi/predicates/artifact-manifest/v1"
MANIFEST_NAME = "release-manifest.json"
# What the release consists of. Withheld material (prompts, held-out items, raw generations)
# is never in these trees; their commitments live in the predicate instead (merkle_commit.py).
INCLUDE_DIRS = ("results", "reports", "scripts", "data", "ecosystem_advisor")
INCLUDE_FILES = ("README.md", "LICENSE", "requirements.txt", "modal_app.py", "CITATION.cff")
SKIP_SUFFIXES = {".pyc"}


def sha256_file(path: Path) -> tuple[str, int]:
    h, n = hashlib.sha256(), 0
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
            n += len(chunk)
    return h.hexdigest(), n


def collect_subjects() -> list[dict]:
    out = []
    seen = set()
    def add(p: Path):
        if p in seen or p.suffix in SKIP_SUFFIXES or not p.is_file():
            return
        if p.name == MANIFEST_NAME or "__pycache__" in p.parts:
            return
        seen.add(p)
        digest, size = sha256_file(p)
        out.append({"name": p.relative_to(ROOT).as_posix(),
                    "digest": {"sha256": digest}, "bytes": size})
    for rel in INCLUDE_FILES:
        p = ROOT / rel
        if p.exists():
            add(p)
    for d in INCLUDE_DIRS:
        base = ROOT / d
        if base.exists():
            for p in sorted(base.rglob("*")):
                add(p)
    out.sort(key=lambda s: s["name"])
    return out


def git_commit() -> str | None:
    try:
        r = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"],
                           capture_output=True, text=True, timeout=10)
        return r.stdout.strip() if r.returncode == 0 else None
    except Exception:
        return None


def load_item_commitment() -> dict | None:
    """Pick up a Merkle commitment written by merkle_commit.py, if the authors have run it."""
    p = ROOT / "data" / "item-commitment.json"
    if p.exists():
        try:
            return json.loads(p.read_text())
        except json.JSONDecodeError:
            return None
    return None


def build() -> dict:
    predicate: dict = {
        "run": {"kind": "eval-release", "repo": "Bioaligned/ecosystem_advisor_release"},
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    commit = git_commit()
    if commit:
        predicate["run"]["commit"] = commit
    commitment = load_item_commitment()
    if commitment:
        predicate["withheld_items_commitment"] = commitment
    return {"_type": STATEMENT, "subject": collect_subjects(),
            "predicateType": PREDICATE, "predicate": predicate}


def main() -> int:
    manifest = build()
    out = ROOT / MANIFEST_NAME
    out.write_text(json.dumps(manifest, indent=2) + "\n")
    canon = json.dumps(manifest, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
    print(f"release-manifest sha256:{hashlib.sha256(canon).hexdigest()}")
    print(f"subjects: {len(manifest['subject'])}  -> {out}")
    print("next: sign with a DSSE signer (e.g. lessmore-ai-audit pipeline/mandate.py sign-manifest)")
    print("      and anchor the signature where auditors can timestamp it")
    return 0


if __name__ == "__main__":
    sys.exit(main())
