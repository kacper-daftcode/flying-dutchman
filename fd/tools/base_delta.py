#!/usr/bin/env python3
"""Report the in-tree delta vs the pinned exllamav3 base tag.

Flying Dutchman is a fork; this script is the standing audit surface:

  - which files differ from the base tag (new / modified / deleted-renamed),
  - whether the compiled extension (``exllamav3/exllamav3_ext``) has drifted
    from upstream. Ext drift is LEGAL here (kernels are the point of the
    fork) but it flips the distribution regime — upstream wheels stop being
    equivalent — so it is reported loudly and must be announced in
    UPSTREAM.md before the first such commit lands.

Exit code is always 0 unless git itself fails; this guard informs, the
contract (AGENTS.md) decides.
Usage: python3 dutchman/tools/base_delta.py [--base TAG]
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]

# Fork-owned paths: not part of the upstream-tree delta by definition.
FORK_ONLY = ["fd", "internal",
             "README.md", "NOTICE", "AGENTS.md", "UPSTREAM.md"]

EXT_PREFIX = "exllamav3/exllamav3_ext/"


def git(*args: str) -> str:
    return subprocess.check_output(["git", "-C", str(REPO), *args], text=True)


def default_base() -> str:
    text = (REPO / "UPSTREAM.md").read_text(encoding="utf-8")
    m = re.search(r"\*\*base tag\*\*\s*\|\s*`([^`]+)`", text)
    if not m:
        sys.exit("UPSTREAM.md: could not find the '**base tag**' row")
    return m.group(1)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base", default=None, help="base tag (default: UPSTREAM.md)")
    args = ap.parse_args()
    base = args.base or default_base()

    pathspec = ["--", ".", *[f":(exclude){p}" for p in FORK_ONLY]]
    name_status = git("diff", "--name-status", "-M", f"{base}..HEAD", *pathspec)
    numstat = git("diff", "--numstat", f"{base}..HEAD", *pathspec)

    added, modified, other = [], [], []
    for line in name_status.splitlines():
        status, _, path = line.partition("\t")
        (added if status.startswith("A")
         else modified if status.startswith("M")
         else other).append(line if status[0] in "DR" else path)

    plus = minus = 0
    per_dir: dict[str, int] = defaultdict(int)
    ext_paths: list[str] = []
    for line in numstat.splitlines():
        a, d, path = line.split("\t", 2)
        plus += 0 if a == "-" else int(a)
        minus += 0 if d == "-" else int(d)
        per_dir["/".join(path.split("/")[:2])] += 1
        if path.startswith(EXT_PREFIX):
            ext_paths.append(path)

    print(f"base: {base}   HEAD: {git('rev-parse', '--short', 'HEAD').strip()}")
    print(f"delta: {len(added)} new, {len(modified)} modified, "
          f"{len(other)} deleted/renamed, +{plus}/-{minus} lines")
    for d, n in sorted(per_dir.items(), key=lambda kv: -kv[1]):
        print(f"  {n:4d}  {d}")
    if other:
        print("deleted/renamed vs base:")
        print("\n".join(f"  {line}" for line in other[:20]))
    if ext_paths:
        print("\n" + "=" * 62)
        print("EXT DRIFT — exllamav3_ext differs from upstream "
              f"({len(ext_paths)} file(s)):")
        print("\n".join(f"  {p}" for p in ext_paths[:10]))
        print("Upstream wheels are NO LONGER equivalent to this fork; make")
        print("sure UPSTREAM.md announces the regime flip (see AGENTS.md).")
        print("=" * 62)
    else:
        print("ext: bit-identical to upstream — upstream wheels remain "
              "drop-in compatible.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
