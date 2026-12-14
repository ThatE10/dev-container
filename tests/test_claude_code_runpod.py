"""Unit tests for claude_code_runpod.py — the RunPod batch backend.

The HTTP layer is replaced by a scripted fake client, so nothing here reaches
RunPod. The in-pod supervisor is the one exception to "mocked": it is real bash,
run locally against a tiny fake API server, because its behaviour (deadline,
exit record, never re-running, deleting its own pod) is the point.
"""
import http.server
import io
import json
import os
import shutil
import signal
import subprocess
import threading
import time
import urllib.error

import pytest

import claude_code_runpod as rp


# ── Naming ────────────────────────────────────────────────────────────────────

class TestPodName:
    def test_the_watchdog_convention(self):
        assert rp.pod_name("eval-gemma4-baseline", 1765100000) == \
            "job-eval-gemma4-baseline--dl1765100000"

    def test_round_trip(self):
        assert rp.parse_pod_name(rp.pod_name("x", 1796612875)) == ("x", 1796612875)

    def test_slug_never_contains_the_separator(self):
        name = rp.pod_name("My--Odd__Name/with spaces", 1765100000)
        slug, deadline = rp.parse_pod_name(name)
        assert "--" not in slug and deadline == 1765100000
        assert slug == "my-odd-name-with-spaces"

    def test_slug_is_capped(self):
        slug, _ = rp.parse_pod_name(rp.pod_name("a" * 100, 1765100000))
        assert len(slug) <= rp.SLUG_MAX

    @pytest.mark.parametrize("other", ["my-training-pod", "job-x--dlsoon", "job---dl1765100000",
                                       "job-x--dl1765100000-extra", ""])
    def test_other_pods_are_not_job_pods(self, other):
        assert rp.parse_pod_name(other) is None

    def test_deadline_timing_scales_down_for_short_deadlines(self):
        assert rp.deadline_timing(90) == (15, 10)
        assert rp.deadline_timing(8 * 3600) == (120, 60)


# ── The pod request ──────────────────────────────────────────────────────────

def _plan(**kw):
    base = dict(repo="ThatE10/rspd-dev", ref="a" * 40, run_cmd="python x.py",
                deadline_epoch=1765100000, total_seconds=7200, slug="e1",
                image="ghcr.io/thate10/rspd-runtime:latest", secrets=["github_token", "hf_token"])
    base.update(kw)
    return rp.plan_job(**base)


class TestPlan:
    def test_body_shape(self):
        p = _plan()
        b = p["body"]
        assert b["name"] == "job-e1--dl1765100000"
        assert b["cloud"] == "SECURE"
        assert b["entrypoint"][:2] == ["bash", "-c"]
        assert b["env"]["JOB_DEADLINE_EPOCH"] == "1765100000"
        assert "registry" not in b          # the id is resolved at launch
        assert "cpu" in b and "gpu" not in b

    def test_secrets_are_references_never_values(self):
        env = _plan(secrets=["github_token", "hf_token", "wandb_api_key"])["body"]["env"]
        assert env["GH_TOKEN"] == "{{ RUNPOD_SECRET_github_token }}"
        assert env["HF_TOKEN"] == "{{ RUNPOD_SECRET_hf_token }}"
        assert env["WANDB_API_KEY"] == "{{ RUNPOD_SECRET_wandb_api_key }}"

    def test_the_script_clones_at_the_pinned_ref_and_runs_the_command(self):
        script = _plan()["body"]["entrypoint"][2]
        assert "ThatE10/rspd-dev" in script and "a" * 40 in script
        assert "python x.py" in script
        assert "timeout -k 30" in script            # the in-pod deadline
        assert "DEADLINE=1765100000" in script
        assert "CLAUDE_CREDENTIALS" not in script   # no Claude Code in a batch job

    def test_post_clone_and_extra_env(self):
        script = _plan(post_clone="infra/docker/link_env.sh",
                       extra_env={"RSPD_IMAGE": "img:1"})["body"]["entrypoint"][2]
        assert "infra/docker/link_env.sh" in script
        assert "export RSPD_IMAGE='img:1'" in script

    def test_gpu_pod_carries_per_card_minimums(self):
        b = _plan(gpu="H100:2", cpu=32, memory=262144, disk_gb=260)["body"]
        assert b["gpu"] == {"id": "NVIDIA H100 PCIe", "count": 2,
                            "minVcpuCountPerGpu": 16, "minRamPerGpu": 128}
        assert b["disk"] == 260 and "cpu" not in b

    def test_cpu_pod_shape_and_default_disk(self):
        b = _plan(cpu=4, memory=16384)["body"]
        assert b["cpu"] == {"id": "cpu3g", "vcpuCount": 4}
        assert b["disk"] == 20

    def test_network_volume_and_data_centers(self):
        b = _plan(network_volumes={"/root/artifacts": "vol123"},
                  data_center_ids=["US-TX-3"])["body"]
        assert b["mounts"] == {"network": [{"volumeId": "vol123", "path": "/root/artifacts"}]}
        assert b["dataCenterIds"] == ["US-TX-3"]

    def test_global_volume_beside_network_volumes(self):
        b = _plan(network_volumes={"/volumes/A": "na", "/volumes/B": "nb"},
                  global_volume=("g1", "/volumes/G"))["body"]
        assert b["mounts"] == {
            "network": [{"volumeId": "na", "path": "/volumes/A"},
                        {"volumeId": "nb", "path": "/volumes/B"}],
            "global": [{"volumeId": "g1", "path": "/volumes/G"}]}

    def test_global_volume_alone(self):
        b = _plan(global_volume=("g1", "/volumes/G"))["body"]
        assert b["mounts"] == {"global": [{"volumeId": "g1", "path": "/volumes/G"}]}

    def test_no_volumes_no_mounts(self):
        assert "mounts" not in _plan()["body"]

    @pytest.mark.parametrize("network, glob, match", [
        ({f"/v/{i}": f"n{i}" for i in range(5)}, None, "at most 4 network"),
        ({"/v/a": "x"}, ("x", "/v/g"), "mounted once"),
        ({"/v/a": "a"}, ("g", "/v/a/inner"), "overlap"),
        ({"/v/a": "a", "/v/a/": "b"}, None, "overlap"),
        ({"/": "a"}, ("g", "/v/g"), "overlap"),
        (None, ("g", "relative/path"), "absolute"),
    ])
    def test_mount_limits(self, network, glob, match):
        with pytest.raises(rp.RunPodError, match=match):
            _plan(network_volumes=network, global_volume=glob)

    def test_sibling_paths_with_a_common_prefix_do_not_overlap(self):
        assert rp.volume_mounts({"/v/a": "a", "/v/ab": "b"}, None)["network"][1]["path"] == "/v/ab"

    def test_job_script_cannot_break_the_heredoc(self):
        with pytest.raises(ValueError):
            rp.build_supervisor("echo hi\nCCM_JOB_EOF\necho escaped", 1765100000, 15, 10)

    def test_price(self):
        assert _plan(gpu="L40S")["usd_hr"] == pytest.approx(1.09)


# ── A scripted fake of the HTTP layer ────────────────────────────────────────

class FakeClient:
    """Answers get_pod / exec from scripts; records every call."""

    def __init__(self, pods=None, reads=None, secrets=("github_token", "hf_token"),
                 registries=None):
        self.calls = []
        self._pods = list(pods or [])
        self._reads = list(reads or [])
        self._secrets = set(secrets)
        self._regs = dict(registries or {})
        self.terminated = []
        self.created = None

    def secret_names(self):
        self.calls.append("secrets")
        return self._secrets

    def registry_ids(self):
        self.calls.append("registries")
        return self._regs

    def create_pod(self, body):
        self.calls.append("create")
        self.created = body
        return {"id": "pod1", "dataCenterId": "US-X", "cost": 0.06}

    def get_pod(self, pod_id):
        self.calls.append("get")
        if not self._pods:
            return {"status": "RUNNING"}
        nxt = self._pods.pop(0)
        if isinstance(nxt, BaseException):
            raise nxt
        return nxt

    def exec(self, pod_id, argv, timeout_s=20):
        self.calls.append("exec")
        if not self._reads:
            return 409, {"detail": "starting"}
        return self._reads.pop(0)

    def terminate(self, pod_id):
        self.calls.append("terminate")
        self.terminated.append(pod_id)
        return True


def read(text="", exit_rec=None, off=0, n=None):
    n = len(text.encode()) if n is None else n
    head = (f"CCM_EXIT {exit_rec}\n" if exit_rec else "") + f"CCM_READ {off} {n}\nCCM_DATA\n"
    return 200, {"exitCode": 0, "stdout": head + text, "stderr": "", "timedOut": False}


RUNNING = {"status": "RUNNING"}


class Clock:
    def __init__(self, t=1_000_000.0):
        self.t = t

    def __call__(self):
        return self.t

    def sleep(self, s):
        self.t += s


def _follow(client, deadline=1_000_000 + 3600, clock=None):
    clock = clock or Clock()
    out = io.StringIO()
    rc = rp.follow(client, "pod1", deadline, created_at=clock(), out=out,
                   clock=clock, sleep=clock.sleep)
    return rc, out.getvalue()


class TestFollow:
    def test_success_streams_the_log_and_terminates(self):
        c = FakeClient(reads=[(409, {}), read("hello\n"), read("bye\n", exit_rec="0 done")])
        rc, out = _follow(c)
        assert rc == 0
        assert "hello\nbye\n" in out
        assert c.terminated == ["pod1"]
        assert "first log output" in out

    def test_job_failure_is_the_launchers_exit_status(self):
        c = FakeClient(reads=[read("boom\n", exit_rec="3 done")])
        rc, _ = _follow(c)
        assert rc == 3 and c.terminated == ["pod1"]

    def test_timed_out_job(self):
        c = FakeClient(reads=[read("", exit_rec="124 timeout")])
        assert _follow(c)[0] == rp.RC_TIMED_OUT

    def test_restart_mid_run_is_not_success(self):
        c = FakeClient(reads=[read("", exit_rec="125 restarted")])
        assert _follow(c)[0] == rp.RC_NO_REPORT

    def test_a_full_chunk_is_read_to_the_end_before_reporting(self):
        big = "x" * 10
        c = FakeClient(reads=[read(big, exit_rec="0 done", n=rp.READ_CHUNK),
                              read("tail\n", exit_rec="0 done", off=rp.READ_CHUNK)])
        rc, out = _follow(c)
        assert rc == 0 and "x" * 10 + "tail" in out

    def test_offsets_advance_by_bytes(self):
        c = FakeClient(reads=[read("é\n"), read("", exit_rec="0 done")])
        seen = []
        orig = c.exec
        c.exec = lambda pid, argv, timeout_s=20: (seen.append(argv[-1]), orig(pid, argv))[1]
        _follow(c)
        assert seen == ["0", "3"]          # "é\n" is three bytes

    def test_pod_gone_without_a_record_is_a_failure(self):
        c = FakeClient(pods=[RUNNING, None], reads=[read("partial\n")])
        rc, out = _follow(c)
        assert rc == rp.RC_NO_REPORT and "no result" in out

    def test_exited_pod_without_a_record(self):
        c = FakeClient(pods=[{"status": "EXITED"}])
        rc, _ = _follow(c)
        assert rc == rp.RC_NO_REPORT and c.terminated == ["pod1"]

    def test_transient_api_failure_is_not_a_dead_pod(self):
        c = FakeClient(pods=[{"status": "UNKNOWN"}, RUNNING],
                       reads=[read("", exit_rec="0 done")])
        assert _follow(c)[0] == 0

    def test_exec_refused_means_no_result(self):
        c = FakeClient(pods=[RUNNING, RUNNING, None], reads=[(403, {"detail": "no"})])
        rc, out = _follow(c)
        assert rc == rp.RC_NO_REPORT and "Terminal permission" in out
        assert c.calls.count("exec") == 1

    def test_launcher_kills_an_overdue_pod(self):
        clock = Clock()
        c = FakeClient()                     # never reports, always RUNNING
        rc, out = _follow(c, deadline=clock() + 60, clock=clock)
        assert rc == rp.RC_TIMED_OUT and c.terminated == ["pod1"]
        assert "past its deadline" in out


# ── main(): preflight, deadline, detach ──────────────────────────────────────

def _main(client, **kw):
    args = dict(repo="ThatE10/rspd-dev", ref="b" * 40, hours=1, run_cmd="echo hi",
                image_base="python:3.11-slim", client=client, out=io.StringIO())
    args.update(kw)
    return rp.main(**args)


class TestMain:
    @pytest.mark.parametrize("hours", [None, 0, -1])
    def test_no_launch_without_a_deadline(self, hours):
        c = FakeClient()
        with pytest.raises(rp.RunPodError, match="deadline"):
            _main(c, hours=hours)
        assert "create" not in c.calls

    def test_command_is_required(self):
        with pytest.raises(rp.RunPodError, match="batch jobs only"):
            _main(FakeClient(), run_cmd=None)

    def test_dry_run_creates_nothing(self):
        c = FakeClient()
        out = io.StringIO()
        assert _main(c, dry_run=True, out=out) == 0
        assert c.calls == []
        text = out.getvalue()
        assert "job-rspd-dev--dl" in text and "/h" in text and "deadline" in text

    def test_missing_secret_stops_before_any_pod(self):
        c = FakeClient(secrets=["hf_token"])
        with pytest.raises(rp.RunPodError) as e:
            _main(c)
        assert "`github_token`" in str(e.value) and "Settings > Secrets" in str(e.value)
        assert "create" not in c.calls

    def test_missing_registry_credential_stops_before_any_pod(self):
        c = FakeClient()
        with pytest.raises(rp.RunPodError, match="`ghcr`"):
            _main(c, image_base="ghcr.io/thate10/rspd-runtime:latest")
        assert "create" not in c.calls

    def test_registry_credential_id_is_attached_for_ghcr(self):
        c = FakeClient(registries={"ghcr": "reg9"},
                       reads=[read("", exit_rec="0 done")])
        assert _main(c, image_base="ghcr.io/thate10/rspd-runtime:latest") == 0
        assert c.created["registry"] == "reg9"

    def test_public_image_needs_no_registry(self):
        c = FakeClient(reads=[read("", exit_rec="0 done")])
        assert _main(c) == 0
        assert "registries" not in c.calls and "registry" not in c.created

    def test_no_secrets_skips_the_secret_lookup(self):
        c = FakeClient(reads=[read("", exit_rec="0 done")])
        assert _main(c, secrets=[]) == 0
        assert "secrets" not in c.calls

    def test_exit_status_flows_through(self):
        c = FakeClient(reads=[read("", exit_rec="3 done")])
        assert _main(c) == 3

    def test_deadline_is_in_the_name_and_the_script(self):
        c = FakeClient(reads=[read("", exit_rec="0 done")])
        clock = Clock(1_765_000_000.0)
        _main(c, hours=2, clock=clock)
        slug, deadline = rp.parse_pod_name(c.created["name"])
        assert deadline == 1_765_000_000 + 7200
        assert f"DEADLINE={deadline}" in c.created["entrypoint"][2]

    @pytest.mark.parametrize("hours, seconds", [(0.67, 2412), (0.5, 1800), (1e-6, 1),
                                                (0.0001, 1), (2.00001, 7201)])
    def test_fractional_hours_round_up_to_whole_seconds(self, hours, seconds):
        c = FakeClient(reads=[read("", exit_rec="0 done")])
        _main(c, hours=hours, clock=Clock(1_765_000_000.0))
        assert rp.parse_pod_name(c.created["name"])[1] == 1_765_000_000 + seconds

    def test_dry_run_prints_the_mounts_and_the_pinned_placement(self):
        out = io.StringIO()
        _main(FakeClient(), dry_run=True, out=out, data_center_ids="US-IL-1",
              network_volumes={"/volumes/A": "na"}, global_volume=("g1", "/volumes/G"))
        text = out.getvalue()
        assert "na -> /volumes/A (network), g1 -> /volumes/G (global)" in text
        assert "placement  : US-IL-1 (network volumes pin" in text

    def test_max_seconds_overrides_hours(self):
        c = FakeClient(reads=[read("", exit_rec="0 done")])
        _main(c, hours=5, max_seconds=90, clock=Clock(1_765_000_000.0))
        assert rp.parse_pod_name(c.created["name"])[1] == 1_765_000_090

    def test_detach_returns_without_following(self):
        c = FakeClient()
        assert _main(c, detach=True) == 0
        assert "exec" not in c.calls and "terminate" not in c.calls

    def test_ctrl_c_detaches_and_leaves_the_pod(self):
        c = FakeClient(pods=[KeyboardInterrupt()])
        assert _main(c) == rp.RC_DETACHED
        assert c.terminated == []

    def test_an_error_while_following_terminates_the_pod(self):
        c = FakeClient(pods=[RuntimeError("bug")])
        with pytest.raises(RuntimeError):
            _main(c)
        assert c.terminated == ["pod1"]


# ── The real HTTP client against a fake urlopen ──────────────────────────────

class _Resp:
    def __init__(self, status, body):
        self.status, self._body = status, body

    def read(self):
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


class TestClient:
    def test_headers_and_json(self):
        seen = {}

        def urlopen(req, timeout):
            seen.update(url=req.full_url, method=req.get_method(),
                        headers=dict(req.header_items()), data=req.data)
            return _Resp(201, b'{"id": "p"}')

        c = rp.RunPodClient("k123", urlopen=urlopen)
        assert c.create_pod({"name": "x"}) == {"id": "p"}
        assert seen["url"] == "https://api.runpod.io/v2/pods" and seen["method"] == "POST"
        assert seen["headers"]["Authorization"] == "Bearer k123"
        assert seen["headers"]["User-agent"] == rp.USER_AGENT
        assert json.loads(seen["data"]) == {"name": "x"}

    def test_missing_key_fails_unless_a_proxy_supplies_it(self, monkeypatch):
        monkeypatch.delenv("RUNPOD_AUTH_VIA_PROXY", raising=False)
        with pytest.raises(rp.RunPodError, match="RUNPOD_API_KEY is not set"):
            rp.RunPodClient("")

    def test_proxy_mode_sends_no_authorization_header(self, monkeypatch):
        monkeypatch.setenv("RUNPOD_AUTH_VIA_PROXY", "1")
        seen = {}

        def urlopen(req, timeout):
            seen.update(headers=dict(req.header_items()))
            return _Resp(200, b'{"secrets": []}')

        assert rp.RunPodClient("", urlopen=urlopen).secret_names() == set()
        assert "Authorization" not in seen["headers"]

    def test_proxy_mode_explains_a_401(self, monkeypatch):
        monkeypatch.setenv("RUNPOD_AUTH_VIA_PROXY", "1")

        def urlopen(req, timeout):
            raise urllib.error.HTTPError(req.full_url, 401, "x", {}, io.BytesIO(b'{"detail": "no"}'))

        with pytest.raises(rp.RunPodError, match="network secret"):
            rp.RunPodClient("", urlopen=urlopen).secret_names()

    def test_404_is_gone_and_5xx_is_unknown(self):
        def urlopen(req, timeout):
            code = 404 if req.full_url.endswith("/gone") else 502
            raise urllib.error.HTTPError(req.full_url, code, "x", {}, io.BytesIO(b"{}"))
        c = rp.RunPodClient("k", urlopen=urlopen)
        assert c.get_pod("gone") is None
        assert c.get_pod("flaky")["status"] == "UNKNOWN"

    def test_network_error_is_status_zero(self):
        def urlopen(req, timeout):
            raise urllib.error.URLError("down")
        assert rp.RunPodClient("k", urlopen=urlopen).request("GET", "/v2/pods")[0] == 0

    def test_create_errors_explain_themselves(self):
        def urlopen(req, timeout):
            raise urllib.error.HTTPError(req.full_url, 402, "x", {},
                                         io.BytesIO(b'{"detail": "balance too low"}'))
        with pytest.raises(rp.RunPodError, match="add funds"):
            rp.RunPodClient("k", urlopen=urlopen).create_pod({})

    def test_missing_key(self):
        with pytest.raises(rp.RunPodError, match="RUNPOD_API_KEY"):
            rp.RunPodClient("")

    def test_terminate_accepts_already_gone(self):
        def urlopen(req, timeout):
            raise urllib.error.HTTPError(req.full_url, 404, "x", {}, io.BytesIO(b""))
        assert rp.RunPodClient("k", urlopen=urlopen).terminate("p")


class TestParseRead:
    def test_with_and_without_exit(self):
        assert rp.parse_read("CCM_READ 0 3\nCCM_DATA\nhi\n") == (None, 3, "hi\n")
        assert rp.parse_read("CCM_EXIT 7 done\nCCM_READ 5 0\nCCM_DATA\n") == ((7, "done"), 0, "")

    def test_data_containing_the_marker_words_is_left_alone(self):
        rec, n, text = rp.parse_read("CCM_READ 0 20\nCCM_DATA\nCCM_EXIT 0 done\n")
        assert rec is None and text == "CCM_EXIT 0 done\n"


# ── The supervisor, for real, in local bash ──────────────────────────────────

class _FakeApi(http.server.BaseHTTPRequestHandler):
    deletes = []

    def do_DELETE(self):
        type(self).deletes.append((self.path, self.headers.get("Authorization")))
        self.send_response(204)
        self.end_headers()

    def log_message(self, *a):
        pass


@pytest.fixture
def fake_api():
    _FakeApi.deletes = []
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _FakeApi)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    yield srv, _FakeApi.deletes
    srv.shutdown()


needs_tools = pytest.mark.skipif(not (shutil.which("bash") and shutil.which("timeout")),
                                 reason="needs bash and coreutils timeout")


def _supervise(tmp_path, inner, deadline_in, margin, grace, api, wait_for_deletes=1,
               max_wait=40):
    srv, deletes = api
    job_dir = tmp_path / "job"
    script = rp.build_supervisor(inner, int(time.time()) + deadline_in, margin, grace,
                                 job_dir=str(job_dir))
    env = {**os.environ, "RUNPOD_POD_ID": "podX", "RUNPOD_API_KEY": "pod-scoped-key",
           "CCM_RUNPOD_API": f"http://127.0.0.1:{srv.server_address[1]}"}
    start = len(deletes)
    p = subprocess.Popen(["bash", "-c", script], env=env, start_new_session=True,
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    t0 = time.time()
    try:
        while len(deletes) - start < wait_for_deletes and time.time() - t0 < max_wait:
            time.sleep(0.2)
        time.sleep(0.3)
        assert p.poll() is None, "the supervisor must never exit (RunPod would restart it)"
    finally:
        os.killpg(p.pid, signal.SIGKILL)
        p.wait()
    assert len(deletes) - start >= wait_for_deletes, "the pod never asked to be deleted"
    return job_dir


@needs_tools
class TestSupervisor:
    def test_runs_once_records_the_status_and_deletes_the_pod(self, tmp_path, fake_api):
        inner = 'echo "key in job: ${RUNPOD_API_KEY:-unset}"; echo ran >> "$HOME_RUNS"; exit 3'
        os.environ["HOME_RUNS"] = str(tmp_path / "runs")
        try:
            jd = _supervise(tmp_path, inner, 60, 5, 1, fake_api)
            assert (jd / "exit_code").read_text().split() == ["3", "done"]
            log = (jd / "job.log").read_text()
            assert "key in job: unset" in log, "the job must not see the pod's API key"
            assert "JOB_EXIT_CODE=3 status=done" in log
            path, auth = fake_api[1][-1]
            assert path == "/v2/pods/podX" and auth == "Bearer pod-scoped-key"

            # A container restart re-enters the script: no second run, delete again.
            _supervise(tmp_path, inner, 60, 5, 1, fake_api)
            assert (tmp_path / "runs").read_text().count("ran") == 1
            assert "not running it again" in (jd / "job.log").read_text()
        finally:
            os.environ.pop("HOME_RUNS", None)

    def test_the_deadline_kills_the_job(self, tmp_path, fake_api):
        t0 = time.time()
        jd = _supervise(tmp_path, "echo start; sleep 600; echo never", 8, 3, 1, fake_api)
        assert time.time() - t0 < 30
        assert (jd / "exit_code").read_text().split() == ["124", "timeout"]
        assert "never" not in (jd / "job.log").read_text()

    def test_restart_mid_run_is_recorded_not_rerun(self, tmp_path, fake_api):
        jd = tmp_path / "job"
        jd.mkdir()
        (jd / "started").write_text("1\n")
        _supervise(tmp_path, "echo SHOULD-NOT-RUN", 60, 5, 1, fake_api)
        assert (jd / "exit_code").read_text().split() == ["125", "restarted"]
        assert "SHOULD-NOT-RUN" not in (jd / "job.log").read_text().replace(
            "echo SHOULD-NOT-RUN", "")

    def test_past_deadline_never_runs(self, tmp_path, fake_api):
        jd = _supervise(tmp_path, "echo RAN-ANYWAY", 2, 5, 1, fake_api)
        assert (jd / "exit_code").read_text().split() == ["124", "expired"]
        assert "RAN-ANYWAY" not in (jd / "job.log").read_text()


class TestPlacement:
    """Pods default to North American data centers: jobs download their model
    per run, and that was 15 min in EUR-IS-1 against under 2 in US-CA-2."""

    def test_default_is_north_america(self):
        c = FakeClient(reads=[read("", exit_rec="0 done")])
        _main(c)
        dcs = c.created["dataCenterIds"]
        assert dcs == rp.NORTH_AMERICA_DATA_CENTERS
        assert all(d.startswith(("US-", "CA-")) for d in dcs)

    def test_any_lifts_the_constraint(self):
        c = FakeClient(reads=[read("", exit_rec="0 done")])
        _main(c, data_center_ids="any")
        assert "dataCenterIds" not in c.created

    @pytest.mark.parametrize("value,want", [
        ("US-TX-3,US-CA-2", ["US-TX-3", "US-CA-2"]),
        (["US-TX-3"], ["US-TX-3"]),
        (None, None), ([], None), ("any", None),
        (["north-america", "EU-RO-1"], rp.NORTH_AMERICA_DATA_CENTERS + ["EU-RO-1"]),
    ])
    def test_resolve(self, value, want):
        assert rp.resolve_data_centers(value) == want

    def test_dry_run_shows_the_list(self):
        out = io.StringIO()
        _main(FakeClient(), dry_run=True, out=out)
        assert "placement  : CA-MTL-1, " in out.getvalue()

    def test_landed_data_center_is_reported(self):
        out = io.StringIO()
        _main(FakeClient(reads=[read("", exit_rec="0 done")]), out=out)
        assert "in data center US-X" in out.getvalue()
