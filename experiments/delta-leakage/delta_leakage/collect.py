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


def blocks(log_text: str, name: str) -> list[dict[str, str]]:
    """Every complete block of run ``name`` in ``log_text``, in order (``parse`` keeps the last)."""
    out: list[dict[str, str]] = []
    chunks: list[str] | None = None
    for line in log_text.splitlines():
        if line.startswith(f"[[RUN-BEGIN {name}]]"):
            chunks = []
            continue
        m = LINE.match(line)
        if m and chunks is not None and m["name"] == name:
            chunks.append(m["chunk"])
            continue
        m = END.match(line)
        if m and chunks is not None and m["name"] == name:
            if len(chunks) == int(m["n"]):
                out.append(json.loads(gzip.decompress(base64.b64decode("".join(chunks)))))
            chunks = None
    return out


def per_group(summaries: list[dict]) -> list[dict[str, dict[str, float]]]:
    """Per-group values recovered from the running summaries written after each group.

    ``summaries[i]`` is ``{cell: {metric: {"mean", "n"}}}`` over the first ``n`` groups; the value
    of group ``n`` is ``n * mean_n - (n - 1) * mean_(n-1)``. Summaries must cover n = 1, 2, ... .
    """
    out: list[dict[str, dict[str, float]]] = []
    prev: dict | None = None
    for i, cur in enumerate(summaries, start=1):
        group: dict[str, dict[str, float]] = {}
        for cell, metrics in cur.items():
            group[cell] = {}
            for metric, v in metrics.items():
                assert v["n"] == i, f"summary {i} covers {v['n']} groups"
                before = prev[cell][metric]["mean"] * (i - 1) if prev else 0.0
                group[cell][metric] = v["mean"] * i - before
        out.append(group)
        prev = cur
    return out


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
    ap.add_argument("--per-group", metavar="RUN", default=None,
                    help="also write <out>/per_group.json: the per-group grid values recovered from every\n"
                         "block of RUN, whose file vpd_partial.json is the running summary after each group")  # fmt: skip
    args = ap.parse_args()
    names = collect(args.log, args.out)
    print(f"collected {len(names)} runs into {args.out}: {', '.join(names)}")
    if args.per_group:
        parts = [json.loads(b["vpd_partial.json"])["grid"] for b in blocks(args.log.read_text(errors="replace"), args.per_group)]
        groups = per_group(parts)
        (args.out / "per_group.json").write_text(json.dumps(groups, indent=1))
        print(f"wrote {args.out / 'per_group.json'}: {len(groups)} groups")


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 2 and sys.argv[1] == "--emit":  # python -m delta_leakage.collect --emit NAME FILE...
        emit_run(sys.argv[2], {Path(f).name: Path(f).read_text() for f in sys.argv[3:]})
    else:
        main()
