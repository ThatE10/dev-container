"""Results of pod jobs, carried through the job log.

A job prints each finished run as tagged lines (``emit_run``); ``collect`` reads a saved job log
and writes the files back out, one directory per run. The log is the only channel a job pod
has to the launcher, so results travel as gzip+base64 text.

    python -m delta_leakage.collect <job log> <output directory>
"""

from __future__ import annotations

import argparse
import base64
import gzip
import json
import re
from pathlib import Path

CHUNK = 3000
LINE = re.compile(r"^R64 (?P<name>[A-Za-z0-9_.+-]+) (?P<chunk>[A-Za-z0-9+/=]+)\s*$")
END = re.compile(r"^\[\[RUN-END (?P<name>[A-Za-z0-9_.+-]+) (?P<n>\d+)\]\]\s*$")


def emit_run(name: str, files: dict[str, str]) -> None:
    """Print ``files`` (file name -> text) of run ``name`` as tagged lines; safe to interleave
    with other runs, since every line carries the run name."""
    blob = base64.b64encode(gzip.compress(json.dumps(files).encode())).decode()
    chunks = [blob[i : i + CHUNK] for i in range(0, len(blob), CHUNK)]
    print(f"[[RUN-BEGIN {name}]]", flush=True)
    for c in chunks:
        print(f"R64 {name} {c}", flush=True)
    print(f"[[RUN-END {name} {len(chunks)}]]", flush=True)


def parse(log_text: str) -> dict[str, dict[str, str]]:
    """Runs whose blocks are complete in ``log_text`` (the last complete block of a run wins)."""
    chunks: dict[str, list[str]] = {}
    done: dict[str, dict[str, str]] = {}
    for line in log_text.splitlines():
        if line.startswith("[[RUN-BEGIN "):
            chunks[line[len("[[RUN-BEGIN ") : -2].strip()] = []
            continue
        m = LINE.match(line)
        if m and m["name"] in chunks:
            chunks[m["name"]].append(m["chunk"])
            continue
        m = END.match(line)
        if m and len(chunks.get(m["name"], [])) == int(m["n"]):
            done[m["name"]] = json.loads(gzip.decompress(base64.b64decode("".join(chunks.pop(m["name"])))))
    return done


def collect(log: Path, out: Path) -> list[str]:
    runs = parse(log.read_text(errors="replace"))
    for name, files in runs.items():
        d = out / name
        d.mkdir(parents=True, exist_ok=True)
        for fname, text in files.items():
            assert "/" not in fname and not fname.startswith("."), fname
            (d / fname).write_text(text)
    return sorted(runs)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("log", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--emit", nargs="+", metavar=("NAME", "FILE"),
                    help="instead of collecting: print run NAME with the given files (used inside the job)")  # fmt: skip
    args = ap.parse_args()
    names = collect(args.log, args.out)
    print(f"collected {len(names)} runs into {args.out}: {', '.join(names)}")


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 2 and sys.argv[1] == "--emit":  # python -m delta_leakage.collect --emit NAME FILE...
        emit_run(sys.argv[2], {Path(f).name: Path(f).read_text() for f in sys.argv[3:]})
    else:
        main()
