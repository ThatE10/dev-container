"""Results carried through a job log: what is emitted is what is collected."""

import contextlib
import io

from delta_leakage import collect


def emitted(name: str, files: dict[str, str]) -> list[str]:
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        collect.emit_run(name, files)
    return buf.getvalue().splitlines()


def test_round_trip_with_interleaved_runs_and_other_output(tmp_path):
    a = {"results.json": '{"x": 1, "text": "' + "é" * 5000 + '"}', "metrics.jsonl": "{}\n{}\n"}
    b = {"results.json": '{"x": 2}'}
    la, lb = emitted("run_a", a), emitted("nsweep_m0.1_c1e-05", b)
    lines = ["[job] something else", la[0], lb[0]]
    for i in range(max(len(la), len(lb))):  # interleave the two runs line by line
        lines += la[1 + i : 2 + i] + ["progress 10%"] + lb[1 + i : 2 + i]
    log = tmp_path / "job.log"
    log.write_text("\n".join(lines) + "\n")
    names = collect.collect(log, tmp_path / "out")
    assert names == ["nsweep_m0.1_c1e-05", "run_a"]
    assert (tmp_path / "out/run_a/results.json").read_text() == a["results.json"]
    assert (tmp_path / "out/run_a/metrics.jsonl").read_text() == a["metrics.jsonl"]
    assert (tmp_path / "out/nsweep_m0.1_c1e-05/results.json").read_text() == b["results.json"]


def test_a_block_cut_off_by_the_end_of_the_log_is_not_collected(tmp_path):
    lines = emitted("cut", {"results.json": "x" * 20000})
    assert collect.parse("\n".join(lines[:-1])) == {}
    assert collect.parse("\n".join(lines[:2] + lines[3:])) == {}  # a missing line fails the count
    assert list(collect.parse("\n".join(lines))) == ["cut"]


def test_blocks_and_per_group_recover_the_group_values(capsys):
    """Every block of a run is read in order, and differencing the running means gives the groups."""
    import json
    import math

    from delta_leakage import collect
    from delta_leakage.masked_eval import GridStats

    values = [{"target": {"ce": 2.5}, "a": {"ce": 3.0, "kl": 0.4}},
              {"target": {"ce": 2.7}, "a": {"ce": 3.3, "kl": 0.5}},
              {"target": {"ce": 2.4}, "a": {"ce": 2.8, "kl": 0.2}}]  # fmt: skip
    stats = GridStats()
    for v in values:
        stats.add(v)
        collect.emit_run("ev_partial", {"vpd_partial.json": json.dumps({"grid": stats.summary()})})
        print("unrelated line")
    log = capsys.readouterr().out
    got = collect.per_group([json.loads(b["vpd_partial.json"])["grid"] for b in collect.blocks(log, "ev_partial")])
    assert len(got) == 3
    for g, v in zip(got, values, strict=True):
        for cell in v:
            for metric in v[cell]:
                assert math.isclose(g[cell][metric], v[cell][metric], rel_tol=1e-12)
