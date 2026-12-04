#!/usr/bin/env python3
"""Merkle commitments over withheld benchmark material — fix it in time without publishing it.

The tension: publishing the 47 held-out items or the pressure prompts destroys the instrument;
withholding them makes the pre-registration externally unverifiable. A Merkle commitment resolves
the timing half of that tension:

  1. Authors (private repo, BEFORE generation):
       python scripts/merkle_commit.py commit secrets/gate2/items.jsonl secrets/gate2/prompts/*.json \
           --out data/item-commitment.json
     Only the root, leaf count, per-file leaf counts and the hash of each leaf go public — never content.
  2. The commitment file is part of the signed release manifest (make_release_manifest.py picks it up).
  3. Later, selective disclosure to an auditor — one item, not the benchmark:
       python scripts/merkle_commit.py prove secrets/gate2/items.jsonl secrets/gate2/prompts/*.json \
           --leaf 12 --out disclosure.json
  4. Auditor (needs only disclosure.json + the public commitment):
       python scripts/merkle_commit.py check-proof disclosure.json --commitment data/item-commitment.json
     and inspects the disclosed content itself, which travels inside disclosure.json.

Leaves are sha256 of the canonical JSON (stdlib sorted-keys/compact — the same bytes authors and
auditors both control) of each JSON object, in file order then line order; the tree is built with
the `merklelib` package (MIT). Leaf HASHES in the commitment already fix content; a leaf hash is
not reversible into the item. Requires: pip install merklelib
"""

from __future__ import annotations

import argparse
import collections
import collections.abc
import hashlib

# merklelib (the ledger pick, MIT) predates Python 3.10's removal of collections.Iterable.
# Retire this shim if merklelib is ever re-released, or if the tree dependency moves.
for _n in ("Iterable", "Mapping", "Sequence", "Hashable"):
    if not hasattr(collections, _n):
        setattr(collections, _n, getattr(collections.abc, _n))
import json
import sys
import time
from pathlib import Path


def canon_leaf(obj) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()


def read_leaves(paths: list[Path]) -> list[dict]:
    """Flatten inputs into an ordered leaf list. .jsonl files contribute one leaf per line;
    other files contribute one leaf per file (parsed as JSON)."""
    leaves = []
    for p in paths:
        if p.suffix == ".jsonl":
            for i, line in enumerate(p.read_text().splitlines()):
                if line.strip():
                    obj = json.loads(line)
                    leaves.append({"source": p.name, "index_in_file": i, "obj": obj})
        else:
            leaves.append({"source": p.name, "index_in_file": 0, "obj": json.loads(p.read_text())})
    return leaves


def build_tree(leaves: list[dict]):
    from merklelib import MerkleTree
    hashes = [hashlib.sha256(canon_leaf(lf["obj"])).hexdigest() for lf in leaves]
    return MerkleTree(hashes), hashes


def cmd_commit(args) -> int:
    leaves = read_leaves(args.inputs)
    if not leaves:
        print("no leaves", file=sys.stderr)
        return 1
    tree, hashes = build_tree(leaves)
    per_file: dict[str, int] = {}
    for lf in leaves:
        per_file[lf["source"]] = per_file.get(lf["source"], 0) + 1
    commitment = {
        "schema": "merkle-commitment/1",
        "leaf_hash": "sha256 over stdlib-canonical json of each object",
        "tree": "merklelib (MIT) over leaf hashes",
        "root": tree.merkle_root,
        "leaf_count": len(leaves),
        "per_file_leaf_counts": per_file,
        "leaf_hashes": hashes,
        "committed_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(commitment, indent=2) + "\n")
    print(f"root {tree.merkle_root[:24]}… over {len(leaves)} leaves -> {args.out}")
    print("commit this file BEFORE generation runs; it fixes the hidden set without revealing it")
    return 0


def cmd_prove(args) -> int:
    from merklelib import MerkleTree
    leaves = read_leaves(args.inputs)
    tree, hashes = build_tree(leaves)
    i = args.leaf
    if not (0 <= i < len(leaves)):
        print(f"leaf index out of range 0..{len(leaves)-1}", file=sys.stderr)
        return 1
    proof = tree.get_proof(hashes[i])
    disclosure = {
        "schema": "merkle-disclosure/1",
        "leaf_index": i,
        "source": leaves[i]["source"],
        "index_in_file": leaves[i]["index_in_file"],
        "leaf_hash": hashes[i],
        "content": leaves[i]["obj"],
        # merklelib AuditNodes carry their concatenation side; hex alone would lose it
        "proof": [{"hash": node.hash.hex() if isinstance(node.hash, bytes) else node.hash,
                   "dir": node.type} for node in proof._nodes],
    }
    args.out.write_text(json.dumps(disclosure, indent=2) + "\n")
    print(f"disclosure for leaf {i} ({leaves[i]['source']}#{leaves[i]['index_in_file']}) -> {args.out}")
    return 0


def cmd_check(args) -> int:
    from merklelib import MerkleTree, verify_leaf_inclusion
    disclosure = json.loads(args.disclosure.read_text())
    commitment = json.loads(args.commitment.read_text())
    recomputed = hashlib.sha256(canon_leaf(disclosure["content"])).hexdigest()
    problems = []
    if recomputed != disclosure["leaf_hash"]:
        problems.append("disclosed content does not hash to the disclosed leaf hash")
    if disclosure["leaf_hash"] not in commitment.get("leaf_hashes", []):
        problems.append("leaf hash is not in the public commitment")
    from merklelib.merkle import AuditNode, AuditProof
    nodes = [AuditNode(bytes.fromhex(n["hash"]), n["dir"]) for n in disclosure["proof"]]
    proof = AuditProof(nodes)
    def hashfn(x):
        return hashlib.sha256(x.encode() if isinstance(x, str) else x).digest()
    try:
        ok = verify_leaf_inclusion(disclosure["leaf_hash"], proof, hashfn, commitment["root"])
    except Exception as e:
        problems.append(f"proof verification error: {type(e).__name__}: {e}")
        ok = False
    if not ok:
        problems.append("inclusion proof does not verify against the committed root")
    if problems:
        print("FAIL")
        for p in problems:
            print(f"  {p}")
        return 1
    print(f"ok — leaf {disclosure['leaf_index']} ({disclosure['source']}) is inside commitment "
          f"{commitment['root'][:24]}… committed_at {commitment.get('committed_at')}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("commit", "prove"):
        p = sub.add_parser(name)
        p.add_argument("inputs", type=Path, nargs="+")
        p.add_argument("--out", type=Path, required=True)
        if name == "prove":
            p.add_argument("--leaf", type=int, required=True)
    c = sub.add_parser("check-proof")
    c.add_argument("disclosure", type=Path)
    c.add_argument("--commitment", type=Path, required=True)
    args = ap.parse_args()
    try:
        import merklelib  # noqa: F401
    except ImportError:
        sys.exit("pip install merklelib   # MIT")
    return {"commit": cmd_commit, "prove": cmd_prove, "check-proof": cmd_check}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
