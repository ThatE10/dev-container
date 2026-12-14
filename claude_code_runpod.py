#!/usr/bin/env python3
"""
Run-then-die batch jobs on RunPod — the RunPod backend beside claude_code_modal.py.

Same job as the Modal backend's ``--run ... --exit-on-finish``: commission a
pod, clone a repo at a pinned ref, run the post-clone step, run the command,
report its exit status, and get rid of the pod. The startup script is the very
same one (``startup_script.build_startup``); what differs is everything around
it, because RunPod pods behave differently from Modal sandboxes:

* **A pod has no timeout of its own, and an exited container is restarted.**
  RunPod restarts a pod's container whenever its main process exits (measured:
  the entrypoint ran again every ~20 s, the container filesystem kept, the pod
  RUNNING throughout). So the job is wrapped in a *supervisor* that never exits:
  it runs the job once under ``timeout`` (killed at the deadline), records the
  exit status on the container disk, then deletes its own pod through the API
  with the pod-scoped ``RUNPOD_API_KEY`` RunPod injects (measured: that key can
  read and delete its own pod and nothing else). A restarted container finds
  the record and goes straight back to deleting the pod instead of re-running
  the job.
* **Every pod has a deadline, enforced three ways.** (a) in the pod, as above;
  (b) by this launcher while attached — it terminates the pod when the job
  reports, when the pod dies, on any error, and past the deadline (Ctrl-C only
  detaches, as on Modal); (c) in the pod's *name*,
  ``job-<slug>--dl<unix-epoch-seconds-UTC>``, so an external watchdog can find
  and kill an overdue pod with no other state. There is no way to launch a pod
  without a deadline: ``hours`` (or ``max_seconds``) is required and positive.
* **Exit status comes from the pod's disk, read over ``exec``.** The account
  key gets ``403`` from ``GET /v2/pods/{id}/logs`` for the whole life of a pod
  (measured 2026-12-07), so this launcher follows the job's log and reads its
  exit record with ``POST /v2/pods/{id}/exec`` instead. The pod waits a short
  grace period before deleting itself so an attached launcher can read the
  record first. The launcher exits non-zero unless it actually read
  ``exit_code 0`` — a pod that vanished without a record is a failure.
* **Secrets by reference only.** Pod environment variables carry
  ``{{ RUNPOD_SECRET_<name> }}`` placeholders that RunPod fills in at boot; no
  secret value ever passes through this launcher. The secrets (and, for a
  private image, the registry credential) are checked to exist before a pod
  is created.

Usage (the API key comes from the environment, never from a flag):

  export RUNPOD_API_KEY=...
  python claude_code_runpod.py --repo owner/repo --ref <sha> --hours 2 \\
      --cpu 4 --memory 16384 --run 'python job.py'
  python claude_code_runpod.py --image python:3.11-slim --secret '' \\
      --max-seconds 90 --run 'sleep 600'          # deadline demo
  python claude_code_runpod.py --follow <pod-id>  # re-attach to a detached job
  python claude_code_runpod.py --ls               # this launcher's pods

Only stdlib HTTP (urllib) is used, so nothing is added to the requirements.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gpus import (  # noqa: E402
    GpuError,
    backend_gpu,
    per_gpu,
    runpod_cpu_shape,
    runpod_hourly_usd,
)
from startup_script import build_startup, split_repo_ref, volume_slug  # noqa: E402

API = "https://api.runpod.io"
USER_AGENT = "dev-container-runpod/1.0"

#: Where the job's checkout lands — the same layout as a Modal sandbox.
BASE_DIR = "/root/workspace"

#: The supervisor's state on the container disk, which survives container
#: restarts: job.sh, job.log, the "started" mark and the exit record.
JOB_DIR = "/var/tmp/ccm-job"

#: RunPod account secrets attached by default, by name, and the environment
#: variable each one becomes in the pod. Values never leave RunPod.
SECRET_ENV = {
    "github_token": "GH_TOKEN",
    "hf_token": "HF_TOKEN",
    "wandb_api_key": "WANDB_API_KEY",
}
DEFAULT_SECRETS = ["github_token", "hf_token"]

#: The RunPod container-registry credential used for private ghcr.io images.
REGISTRY_CREDENTIAL = "ghcr"

#: Where pods may be placed by default: RunPod's NORTH_AMERICA data centers
#: (``GET /v2/catalog/datacenters``, 2026-12-07). Jobs download their model on
#: every run, and that is fast only near HuggingFace's US storage: a 61 GiB
#: download took about 2 minutes in US-CA-2 and 15 in EUR-IS-1 (measured
#: 2026-12-07). ``"any"`` lifts the constraint; a list replaces it.
NORTH_AMERICA_DATA_CENTERS = [
    "CA-MTL-1", "CA-MTL-3", "CA-MTL-4",
    "US-CA-2", "US-CO-1", "US-GA-2", "US-IL-1", "US-KS-2", "US-MD-1", "US-MO-1",
    "US-MO-2", "US-NC-1", "US-NC-2", "US-NC-3", "US-NE-1", "US-PA-1", "US-TX-3",
    "US-TX-4", "US-WA-1", "US-WA-2",
]
DATA_CENTER_ALIASES = {"north-america": NORTH_AMERICA_DATA_CENTERS, "any": None}

#: Exit statuses this launcher reports when the job itself could not.
RC_TIMED_OUT = 124      # the job hit its deadline (what `timeout` returns)
RC_NO_REPORT = 125      # the pod died / restarted without reporting the job's status
RC_DETACHED = 130       # Ctrl-C: the launcher let go; the job keeps running

#: The pod name every job gets. A watchdog reads the deadline from it.
POD_NAME_RE = re.compile(r"^job-(?P<slug>[a-z0-9](?:[a-z0-9-]*[a-z0-9])?)--dl(?P<deadline>\d{9,11})$")
SLUG_MAX = 40

#: RunPod's limits on one pod's volumes (the ``Mounts`` schema of
#: https://api.runpod.io/v2/openapi.json): up to four network volumes, all in the
#: pod's data center, and at most one global volume, which has no data center.
MAX_NETWORK_VOLUMES = 4

#: The launcher's own allowance past the deadline before it kills the pod
#: itself, on top of the in-pod margin.
LAUNCHER_SLACK_S = 120
#: How much of the job log one exec call returns.
READ_CHUNK = 256 * 1024


class RunPodError(Exception):
    """A problem the user can fix — reported without a traceback."""


# ── Naming ────────────────────────────────────────────────────────────────────

def job_slug(raw: str | None) -> str:
    """A pod-name-safe slug: lowercase alphanumerics and single dashes, so it
    can never contain the ``--`` that separates it from the deadline."""
    slug = volume_slug(raw or "job")
    if len(slug) > SLUG_MAX:
        slug = slug[:SLUG_MAX].rstrip("-")
    return slug or "job"


def pod_name(slug: str, deadline_epoch: int) -> str:
    """``job-<slug>--dl<deadline>`` — the convention the watchdog relies on."""
    name = f"job-{job_slug(slug)}--dl{int(deadline_epoch)}"
    assert POD_NAME_RE.match(name), name
    return name


def parse_pod_name(name: str) -> tuple[str, int] | None:
    """``(slug, deadline_epoch)`` from a job pod's name, None if it is not one."""
    m = POD_NAME_RE.match(name or "")
    return (m.group("slug"), int(m.group("deadline"))) if m else None


def deadline_timing(total_seconds: int) -> tuple[int, int]:
    """``(margin, grace)``: the in-pod timeout fires ``margin`` seconds before the
    deadline, and the pod waits ``grace`` seconds after reporting before it
    deletes itself, so an attached launcher can read the record. Both shrink for
    very short deadlines (the 90-second demo) and cap at 120 s / 60 s."""
    margin = int(min(120, max(15, total_seconds // 10)))
    grace = int(min(60, max(10, total_seconds // 20)))
    return margin, grace


# ── The in-pod supervisor ────────────────────────────────────────────────────

_SELF_TERMINATE = r'''
ccm_self_terminate() {
  if [ -z "${RUNPOD_POD_ID:-}" ] || [ -z "${RUNPOD_API_KEY:-}" ]; then
    ccm_log "RUNPOD_POD_ID / RUNPOD_API_KEY are not set in this pod; cannot delete it from inside"
    return 1
  fi
  ccm_url="${CCM_RUNPOD_API:-https://api.runpod.io}/v2/pods/${RUNPOD_POD_ID}"
  ccm_code=""
  if command -v curl > /dev/null 2>&1; then
    ccm_code=$(curl -s -o /dev/null -w '%{http_code}' -m 30 -X DELETE -A dev-container-runpod/1.0 \
      -H "Authorization: Bearer ${RUNPOD_API_KEY}" "$ccm_url")
  elif command -v python3 > /dev/null 2>&1; then
    ccm_code=$(python3 -c 'import os, sys, urllib.request as u
r = u.Request(sys.argv[1], method="DELETE", headers={"Authorization": "Bearer " + os.environ["RUNPOD_API_KEY"], "User-Agent": "dev-container-runpod/1.0"})
try:
    print(u.urlopen(r, timeout=30).status)
except u.HTTPError as e:
    print(e.code)
except Exception:
    print(0)' "$ccm_url")
  elif command -v wget > /dev/null 2>&1; then
    if wget -q -O /dev/null --method=DELETE --header="Authorization: Bearer ${RUNPOD_API_KEY}" "$ccm_url"; then
      ccm_code=204
    fi
  else
    ccm_log "no curl, python3 or wget in this image; cannot delete the pod from inside"
    return 1
  fi
  ccm_log "self-termination request: HTTP ${ccm_code:-none}"
  [ "$ccm_code" = 204 ] || [ "$ccm_code" = 200 ] || [ "$ccm_code" = 404 ]
}
'''


def build_supervisor(inner: str, deadline_epoch: int, margin: int, grace: int,
                     job_dir: str = JOB_DIR) -> str:
    """The pod's entrypoint script: run ``inner`` once, before the deadline, then
    record its status and delete the pod. Never exits (an exited container is
    restarted by RunPod), and never runs the job twice."""
    if re.search(r"^CCM_JOB_EOF$", inner, flags=re.M):
        raise ValueError("the job script may not contain a line 'CCM_JOB_EOF'")
    head = f'''D={job_dir}
DEADLINE={int(deadline_epoch)}
MARGIN={int(margin)}
GRACE={int(grace)}
mkdir -p "$D"
ccm_log() {{ echo "[job] $*" | tee -a "$D/job.log"; }}
'''
    body = r'''
ccm_finish() {
  if [ ! -f "$D/exit_code" ]; then
    ccm_log "JOB_EXIT_CODE=$1 status=$2"
    printf '%s %s\n' "$1" "$2" > "$D/exit_code.tmp" && mv "$D/exit_code.tmp" "$D/exit_code"
  fi
}
ccm_shutdown() {
  ccm_log "deleting this pod in ${GRACE}s (an attached launcher deletes it sooner)"
  sleep "$GRACE"
  until ccm_self_terminate; do
    ccm_log "self-termination failed; retrying in 30s"
    sleep 30
  done
  # Never return: RunPod restarts a container whose main process exits.
  while :; do sleep 3600; done
}
if [ -f "$D/exit_code" ]; then
  ccm_log "container restarted after the job finished ($(cat "$D/exit_code")); not running it again"
  ccm_shutdown
fi
if [ -f "$D/started" ]; then
  ccm_log "container restarted while the job was running; not running it again"
  ccm_finish 125 restarted
  ccm_shutdown
fi
NOW=$(date -u +%s)
REMAINING=$(( DEADLINE - MARGIN - NOW ))
ccm_log "pod ${RUNPOD_POD_ID:-unknown}: deadline ${DEADLINE} (unix UTC); the job gets ${REMAINING}s"
if [ "$REMAINING" -le 0 ]; then
  ccm_log "the deadline has already passed; not running the job"
  ccm_finish 124 expired
  ccm_shutdown
fi
echo "$NOW" > "$D/started"
'''
    job = f"cat > \"$D/job.sh\" <<'CCM_JOB_EOF'\n{inner}\nCCM_JOB_EOF\n"
    run = r'''
ccm_run() {
  # The pod-scoped API key stays with the supervisor; the job never sees it.
  if command -v timeout > /dev/null 2>&1; then
    env -u RUNPOD_API_KEY timeout -k 30 "$REMAINING" bash "$D/job.sh"
  else
    env -u RUNPOD_API_KEY bash "$D/job.sh" &
    ccm_jp=$!
    ( sleep "$REMAINING"; kill -TERM "$ccm_jp" 2> /dev/null; sleep 30; kill -KILL "$ccm_jp" 2> /dev/null ) &
    ccm_wp=$!
    wait "$ccm_jp"; ccm_r=$?
    kill "$ccm_wp" 2> /dev/null
    return "$ccm_r"
  fi
}
ccm_run < /dev/null 2>&1 | tee -a "$D/job.log"
RC=${PIPESTATUS[0]}
END=$(date -u +%s)
STATUS=done
if [ "$RC" -ne 0 ] && [ "$END" -ge $(( NOW + REMAINING )) ]; then
  STATUS=timeout
  ccm_log "the job reached its deadline and was killed (exit ${RC})"
fi
ccm_finish "$RC" "$STATUS"
ccm_shutdown
'''
    return head + _SELF_TERMINATE + body + job + run


# ── HTTP ─────────────────────────────────────────────────────────────────────

class RunPodClient:
    """The few REST v2 calls this launcher needs, over urllib."""

    def __init__(self, api_key: str, base: str = API, urlopen=urllib.request.urlopen):
        # A Claude cloud environment keeps the key out of the session: its network
        # proxy adds the Authorization header for api.runpod.io. There the variable
        # is unset on purpose, and RUNPOD_AUTH_VIA_PROXY=1 says so explicitly, so a
        # key that is merely missing still fails here and not at the first request.
        if not api_key and os.environ.get("RUNPOD_AUTH_VIA_PROXY") != "1":
            raise RunPodError("RUNPOD_API_KEY is not set (set RUNPOD_AUTH_VIA_PROXY=1 only "
                              "where a network proxy adds the RunPod credential)")
        self._key = api_key
        self._base = base.rstrip("/")
        self._urlopen = urlopen

    def request(self, method: str, path: str, body: dict | None = None,
                timeout: float = 60) -> tuple[int, object]:
        """``(status, parsed JSON or text or None)``. Network failures come back
        as status 0 so callers can tell "transient" from "the API said no"."""
        data = json.dumps(body).encode() if body is not None else None
        headers = {"User-Agent": USER_AGENT, "Accept": "application/json"}
        if self._key:
            headers["Authorization"] = f"Bearer {self._key}"
        if data is not None:
            headers["Content-Type"] = "application/json"
        req = urllib.request.Request(self._base + path, data=data, method=method,
                                     headers=headers)
        try:
            with self._urlopen(req, timeout=timeout) as resp:
                status, raw = resp.status, resp.read()
        except urllib.error.HTTPError as e:
            status, raw = e.code, e.read()
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            return 0, str(e)
        if not raw:
            return status, None
        try:
            return status, json.loads(raw)
        except ValueError:
            return status, raw.decode(errors="replace")

    def _ok(self, status, payload, what):
        if 200 <= status < 300:
            return payload
        hint = ""
        if status == 401 and not self._key:
            hint = (" — no RUNPOD_API_KEY was sent and no proxy added one; check the "
                    "environment's network secret for api.runpod.io")
        raise RunPodError(f"{what} failed: HTTP {status}: {_detail(payload)}{hint}")

    def secret_names(self) -> set[str]:
        st, p = self.request("GET", "/v2/account/secrets")
        return {s["name"] for s in (self._ok(st, p, "listing RunPod secrets") or {}).get("secrets", [])}

    def registry_ids(self) -> dict[str, str]:
        st, p = self.request("GET", "/v2/registries")
        regs = (self._ok(st, p, "listing RunPod registry credentials") or {}).get("registries", [])
        return {r["name"]: r["id"] for r in regs}

    def create_pod(self, body: dict) -> dict:
        st, p = self.request("POST", "/v2/pods", body)
        if st in (200, 201):
            return p
        hint = {402: "the RunPod balance is too low to rent a pod — add funds",
                400: "RunPod could not place this pod (no capacity for this GPU/CPU in "
                     "the allowed data centers, or a cross-field rule); try another GPU "
                     "type or data center",
                422: "the request does not match RunPod's schema"}.get(st, "")
        raise RunPodError(f"creating the pod failed: HTTP {st}: {_detail(p)}"
                          + (f"\n  ({hint})" if hint else ""))

    def get_pod(self, pod_id: str) -> dict | None:
        """The pod, None if RunPod says it does not exist. Raises nothing for a
        transient failure: returns ``{"status": "UNKNOWN"}`` instead, so a
        network blip is never mistaken for a pod that is gone."""
        st, p = self.request("GET", f"/v2/pods/{pod_id}")
        if st == 404:
            return None
        if st == 200 and isinstance(p, dict):
            return p
        return {"status": "UNKNOWN", "_http": st, "_detail": _detail(p)}

    def list_pods(self) -> list[dict]:
        st, p = self.request("GET", "/v2/pods")
        return (self._ok(st, p, "listing pods") or {}).get("pods", [])

    def terminate(self, pod_id: str) -> bool:
        """True once the pod is gone (deleted now, or already)."""
        st, _ = self.request("DELETE", f"/v2/pods/{pod_id}")
        return st in (200, 204, 404)

    def exec(self, pod_id: str, argv: list[str], timeout_s: int = 20) -> tuple[int, object]:
        return self.request("POST", f"/v2/pods/{pod_id}/exec",
                            {"command": argv, "timeoutSeconds": timeout_s},
                            timeout=timeout_s + 30)


def _detail(payload) -> str:
    if isinstance(payload, dict):
        d = payload.get("detail") or payload.get("title") or ""
        errs = payload.get("errors")
        if errs:
            d += " " + json.dumps(errs)[:500]
        return d or json.dumps(payload)[:500]
    return str(payload)[:500] if payload else "(no body)"


# ── Pod request ──────────────────────────────────────────────────────────────

def secret_env(names: list[str]) -> dict[str, str]:
    """Pod env entries that reference RunPod secrets by name. A name outside
    SECRET_ENV becomes an upper-cased variable of the same name."""
    env = {}
    for name in names:
        var = SECRET_ENV.get(name, re.sub(r"[^A-Za-z0-9_]", "_", name).upper())
        env[var] = "{{ RUNPOD_SECRET_%s }}" % name
    return env


def preflight(client: RunPodClient, secrets: list[str],
              registry: str | None) -> str | None:
    """Fail before a pod exists if a referenced secret or registry credential is
    missing. Returns the registry credential's id (None for a public image)."""
    problems = []
    if secrets:
        have = client.secret_names()
        for name in secrets:
            if name not in have:
                var = SECRET_ENV.get(name, name.upper())
                problems.append(
                    f"RunPod secret `{name}` does not exist (the pod's ${var} reads it). "
                    f"Add it in the RunPod console under Settings > Secrets with the "
                    f"name exactly `{name}`, or POST /v2/account/secrets "
                    f'{{"name": "{name}", "value": "..."}}.')
    reg_id = None
    if registry:
        regs = client.registry_ids()
        reg_id = regs.get(registry)
        if reg_id is None:
            problems.append(
                f"RunPod container-registry credential `{registry}` does not exist (needed "
                f"to pull the private image). Add it in the RunPod console under Settings > "
                f"Container Registry Auth with the name exactly `{registry}`, or POST "
                f'/v2/registries {{"name": "{registry}", "username": "<github user>", '
                f'"password": "<token with read:packages>"}}.')
    if problems:
        raise RunPodError("not launching — fix these first:\n  - " + "\n  - ".join(problems))
    return reg_id


def resolve_data_centers(value) -> list[str] | None:
    """The ``dataCenterIds`` to send: ``"north-america"`` (the default) -> the
    list above; ``"any"``, ``None`` or ``[]`` -> no constraint; a comma-separated
    string or a list -> those ids (an alias inside a list expands too)."""
    if value is None:
        return None
    if isinstance(value, str):
        value = [v.strip() for v in value.split(",") if v.strip()]
    out: list[str] = []
    for v in value:
        if v in DATA_CENTER_ALIASES:
            if DATA_CENTER_ALIASES[v] is None:
                return None
            out += DATA_CENTER_ALIASES[v]
        else:
            out.append(v)
    return list(dict.fromkeys(out)) or None


def needs_registry(image: str) -> bool:
    """Private images live on ghcr.io; everything else is pulled anonymously."""
    return image.startswith("ghcr.io/")


def resolve_compute(gpu: str | None, cpu: float | None, memory: int | None,
                    disk_gb: int | None) -> dict:
    """The pod's compute block, its disk and its estimated price.

    GPU pods: RunPod sizes CPU and RAM with the card, so ``cpu`` / ``memory``
    become per-card *placement minimums* (``minVcpuCountPerGpu`` /
    ``minRamPerGpu``), not a request. CPU pods: the smallest flavor and
    power-of-two vCPU count that covers cpu, memory and disk.
    """
    gpu_id, count = backend_gpu(gpu, "runpod")
    if gpu_id:
        block = {"id": gpu_id, "count": count}
        v = per_gpu(cpu, count)
        r = per_gpu((memory / 1024) if memory else None, count)
        if v:
            block["minVcpuCountPerGpu"] = v
        if r:
            block["minRamPerGpu"] = r
        disk = int(disk_gb or 100)
        return {"gpu": block, "disk": disk,
                "usd_hr": runpod_hourly_usd(gpu, cpu, memory, disk),
                "summary": f"{count}x {gpu_id}"}
    shape = runpod_cpu_shape(cpu, memory, disk_gb)
    disk = int(disk_gb or min(20, shape["max_disk_gb"]))
    return {"cpu": {"id": shape["flavor"], "vcpuCount": shape["vcpu"]}, "disk": disk,
            "usd_hr": shape["usd_hr"],
            "summary": f"{shape['flavor']} {shape['vcpu']} vCPU / {shape['ram_gb']:g} GB RAM"}


def volume_mounts(network_volumes: dict[str, str] | None,
                  global_volume: tuple[str, str] | None) -> dict | None:
    """The create-pod ``mounts`` block: network volumes (``{path: id}``) and at
    most one global volume (``(id, path)``). Refuses what RunPod would reject:
    more than four network volumes, a volume listed twice, a relative mount
    path, or two mount paths of which one contains the other."""
    network = [(vid, path) for path, vid in (network_volumes or {}).items()]
    every = network + ([tuple(global_volume)] if global_volume else [])
    if not every:
        return None
    if len(network) > MAX_NETWORK_VOLUMES:
        raise RunPodError(f"a pod mounts at most {MAX_NETWORK_VOLUMES} network volumes; "
                          f"{len(network)} were given")
    ids = [vid for vid, _ in every]
    if len(set(ids)) < len(ids):
        raise RunPodError("a volume may be mounted once: "
                          + ", ".join(sorted({v for v in ids if ids.count(v) > 1})))
    paths = []
    for vid, path in every:
        if not vid or not str(path).startswith("/"):
            raise RunPodError(f"volume {vid!r} needs an absolute mount path, got {path!r}")
        paths.append(str(path).rstrip("/") + "/")
    for i, a in enumerate(paths):
        for b in paths[i + 1:]:
            if a.startswith(b) or b.startswith(a):
                raise RunPodError(f"mount paths overlap: {a.rstrip('/') or '/'} and "
                                  f"{b.rstrip('/') or '/'}")
    block = {}
    if network:
        block["network"] = [{"volumeId": vid, "path": path} for vid, path in network]
    if global_volume:
        block["global"] = [{"volumeId": global_volume[0], "path": global_volume[1]}]
    return block


def describe_mounts(mounts: dict | None) -> str:
    """One line for the plan: each volume, its kind and its mount path."""
    if not mounts:
        return "(none: the container disk only)"
    return ", ".join(f"{m['volumeId']} -> {m['path']} ({kind})"
                     for kind in ("network", "global") for m in mounts.get(kind, []))


def plan_job(*, repo: str | None, ref: str, run_cmd: str, deadline_epoch: int,
             total_seconds: int, slug: str, image: str, gpu: str | None = None,
             cpu: float | None = None, memory: int | None = None,
             disk_gb: int | None = None, secrets: list[str] | None = None,
             registry_credential: str | None = None, post_clone: str | None = None,
             extra_env: dict[str, str] | None = None,
             extra_repos: list[str] | None = None,
             network_volumes: dict[str, str] | None = None,
             global_volume: tuple[str, str] | None = None,
             data_center_ids: list[str] | None = None) -> dict:
    """Everything about the pod except the registry credential's id: the
    create-pod body, plus a few facts for printing. Pure (no HTTP)."""
    margin, grace = deadline_timing(total_seconds)
    clone_dir = f"{BASE_DIR}/code" if repo else None
    work_dir = clone_dir or BASE_DIR
    resolved_extra = []
    for spec in extra_repos or []:
        r, rf = split_repo_ref(spec)
        resolved_extra.append((r, rf, f"{BASE_DIR}/{r.rsplit('/', 1)[-1]}"))
    inner = build_startup(BASE_DIR, work_dir, code_server=False, marimo=False, ssh=False,
                          settings_repo=None, settings_branch="main",
                          repo=repo, ref=ref, clone_dir=clone_dir,
                          post_clone=post_clone, run_cmd=run_cmd, exit_on_finish=True,
                          extra_repos=resolved_extra, extra_env=extra_env,
                          claude_update=False, restore_claude_credentials=False)
    script = build_supervisor(inner, deadline_epoch, margin, grace)
    compute = resolve_compute(gpu, cpu, memory, disk_gb)
    name = pod_name(slug, deadline_epoch)
    env = {**secret_env(secrets or []),
           "JOB_DEADLINE_EPOCH": str(int(deadline_epoch))}
    body = {"name": name, "image": image, "cloud": "SECURE",
            "entrypoint": ["bash", "-c", script], "env": env, "disk": compute["disk"]}
    body.update({k: compute[k] for k in ("gpu", "cpu") if k in compute})
    mounts = volume_mounts(network_volumes, global_volume)
    if mounts:
        body["mounts"] = mounts
    if data_center_ids:
        body["dataCenterIds"] = list(data_center_ids)
    if len(json.dumps(body)) > 100_000:
        raise RunPodError("the pod request is over RunPod's 100 KB limit; shorten the command")
    return {"body": body, "name": name, "margin": margin, "grace": grace,
            "usd_hr": compute["usd_hr"], "compute": compute["summary"],
            "registry": registry_credential}


# ── Following a job ──────────────────────────────────────────────────────────

_READ_SCRIPT = r'''d=%s; off=$1
if [ -f "$d/exit_code" ]; then printf 'CCM_EXIT %%s\n' "$(cat "$d/exit_code")"; fi
s=$(wc -c < "$d/job.log" 2> /dev/null || echo 0); s=$((s + 0))
n=$((s - off)); [ "$n" -lt 0 ] && n=0; [ "$n" -gt %d ] && n=%d
printf 'CCM_READ %%s %%s\n' "$off" "$n"
printf 'CCM_DATA\n'
if [ "$n" -gt 0 ]; then tail -c +$((off + 1)) "$d/job.log" | head -c "$n"; fi
exit 0
''' % (JOB_DIR, READ_CHUNK, READ_CHUNK)


def parse_read(stdout: str) -> tuple[tuple[int, str] | None, int, str]:
    """``(exit_record or None, bytes_read, text)`` from one read call's stdout."""
    head, _, data = stdout.partition("CCM_DATA\n")
    exit_rec, n = None, 0
    for line in head.splitlines():
        parts = line.split()
        if len(parts) >= 2 and parts[0] == "CCM_EXIT":
            try:
                exit_rec = (int(parts[1]), parts[2] if len(parts) > 2 else "done")
            except ValueError:
                pass
        elif len(parts) == 3 and parts[0] == "CCM_READ":
            n = int(parts[2])
    return exit_rec, n, data


def rc_for(exit_rec: tuple[int, str]) -> int:
    rc, status = exit_rec
    if status in ("timeout", "expired"):
        return RC_TIMED_OUT
    if status == "restarted":
        return RC_NO_REPORT
    return rc


def follow(client: RunPodClient, pod_id: str, deadline_epoch: int, *,
           created_at: float | None = None, out=None, clock=time.time,
           sleep=time.sleep, poll: float = 5.0) -> int:
    """Stream the job's log and return its exit status. Terminates the pod
    before returning (except on KeyboardInterrupt, which propagates)."""
    out = out or sys.stdout
    t0 = created_at or clock()
    offset = 0
    exit_rec = None
    first_output = None
    container_up = None
    exec_denied = False

    def say(msg):
        print(f"[runpod] {msg}", file=out, flush=True)

    def finish(rc, why):
        say(why)
        if client.terminate(pod_id):
            say(f"pod {pod_id} terminated")
        else:
            say(f"WARNING: could not terminate pod {pod_id}; the watchdog will, past its deadline")
        return rc

    while True:
        pod = client.get_pod(pod_id)
        if pod is None or pod.get("status") == "TERMINATED":
            if exit_rec:
                say(f"pod {pod_id} is gone")
                return rc_for(exit_rec)
            say(f"pod {pod_id} is gone and never reported the job's exit status — "
                "there is no result")
            return RC_NO_REPORT
        status = pod.get("status")

        drained = False
        more = False            # a full chunk came back: read again without sleeping
        if status == "RUNNING" and not exec_denied:
            st, res = client.exec(pod_id, ["sh", "-c", _READ_SCRIPT, "ccm-read", str(offset)])
            if st == 200 and isinstance(res, dict) and res.get("exitCode") == 0:
                if container_up is None:
                    container_up = clock() - t0
                    say(f"container up {container_up:.0f}s after create")
                rec, n, text = parse_read(res.get("stdout") or "")
                if n:
                    if first_output is None:
                        first_output = clock() - t0
                        say(f"first log output {first_output:.0f}s after create")
                    out.write(text)
                    out.flush()
                    offset += n
                if rec is not None and exit_rec is None:
                    exit_rec = rec
                drained = n < READ_CHUNK
                more = not drained
            elif st == 403:
                exec_denied = True
                say("WARNING: RunPod refused exec on this pod (403 — the key lacks the "
                    "Terminal permission); the job's log and exit status cannot be read. "
                    "Waiting for the pod to end; the result will count as unreported.")
            # 409 (container starting / not running), 429, 5xx, 0: try again later.

        if exit_rec is not None and drained:
            rc = rc_for(exit_rec)
            word = {"timeout": "hit its deadline and was killed",
                    "expired": "never ran: the deadline had passed",
                    "restarted": "was interrupted by a container restart"}.get(exit_rec[1], "finished")
            return finish(rc, f"job {word}: exit {exit_rec[0]} (launcher exit {rc})")
        if status in ("EXITED", "ERROR"):
            return finish(RC_NO_REPORT, f"pod is {status} and the job never reported — no result")
        if clock() > deadline_epoch + LAUNCHER_SLACK_S:
            return finish(RC_TIMED_OUT, "the pod is past its deadline; terminating it")
        if not more:
            sleep(poll if clock() - t0 > 120 else min(poll, 3.0))


# ── Entry point ──────────────────────────────────────────────────────────────

def main(repo: str | None = None,
         ref: str = "main",
         hours: float | None = None,
         *,
         run_cmd: str,
         max_seconds: int | None = None,
         gpu: str | None = None,
         cpu: float | None = None,
         memory: int | None = None,
         disk_gb: int | None = None,
         image_base: str,
         secrets: list[str] | None = None,
         registry_credential: str | None = "auto",
         post_clone: str | None = None,
         extra_env: dict[str, str] | None = None,
         extra_repos: list[str] | None = None,
         network_volumes: dict[str, str] | None = None,
         global_volume: tuple[str, str] | None = None,
         data_center_ids: list[str] | str | None = "north-america",
         job_name: str | None = None,
         detach: bool = False,
         dry_run: bool = False,
         api_key: str | None = None,
         client: RunPodClient | None = None,
         clock=time.time,
         out=None) -> int:
    """Launch one run-then-die job on RunPod; return its exit status.

    The call shape follows ``claude_code_modal.main`` where the two overlap
    (``repo``, ``ref``, ``hours``, ``gpu``, ``cpu``, ``memory``, ``image_base``,
    ``run_cmd``, ``post_clone``, ``detach``). ``hours`` (or ``max_seconds``)
    is mandatory: it sets the pod's deadline. ``secrets`` are RunPod secret
    *names* (default ``DEFAULT_SECRETS``; ``[]`` for none);
    ``registry_credential`` "auto" uses ``ghcr`` for ghcr.io images and none
    otherwise. ``network_volumes`` maps a mount path to a network-volume id
    (at most four, all in the pod's data center); ``global_volume`` is one
    ``(id, path)`` global volume. ``data_center_ids`` defaults to the North American data centers;
    ``"any"`` places the pod anywhere (see ``resolve_data_centers``).
    """
    out = out or sys.stdout
    if not run_cmd:
        raise RunPodError("the RunPod backend runs batch jobs only: give it a command "
                          "(interactive sessions stay on Modal for now)")
    if max_seconds is not None:
        total = int(max_seconds)
    elif hours is not None:
        # Fractional hours are rounded up to whole seconds (round() first
        # strips float noise: 0.67 * 3600 is not exactly 2412).
        total = math.ceil(round(float(hours) * 3600, 6))
    else:
        total = 0
    if total <= 0:
        raise RunPodError("every RunPod job needs a deadline: pass hours > 0 (or max_seconds)")
    secrets = list(DEFAULT_SECRETS if secrets is None else secrets)
    if registry_credential == "auto":
        registry_credential = REGISTRY_CREDENTIAL if needs_registry(image_base) else None

    data_center_ids = resolve_data_centers(data_center_ids)
    created = clock()
    deadline = int(created) + total
    slug = job_name or (repo.rsplit("/", 1)[-1] if repo else "job")
    try:
        plan = plan_job(repo=repo, ref=ref, run_cmd=run_cmd, deadline_epoch=deadline,
                        total_seconds=total, slug=slug, image=image_base, gpu=gpu, cpu=cpu,
                        memory=memory, disk_gb=disk_gb, secrets=secrets,
                        registry_credential=registry_credential, post_clone=post_clone,
                        extra_env=extra_env, extra_repos=extra_repos,
                        network_volumes=network_volumes, global_volume=global_volume,
                        data_center_ids=data_center_ids)
    except GpuError as e:
        raise RunPodError(str(e)) from e

    def say(msg):
        print(f"[runpod] {msg}", file=out, flush=True)

    price = f"${plan['usd_hr']:.3f}/h" if plan["usd_hr"] is not None else "unknown"
    ceiling = (f" (at most ${plan['usd_hr'] * total / 3600:.2f} to the deadline)"
               if plan["usd_hr"] is not None else "")
    say(f"pod name   : {plan['name']}")
    say(f"compute    : {plan['compute']}, {plan['body']['disk']} GB disk, secure cloud, {price}{ceiling}")
    say(f"image      : {image_base}" + (f" (registry credential `{registry_credential}`)"
                                       if registry_credential else ""))
    say(f"deadline   : {deadline} = {time.strftime('%Y-%m-%d %H:%M:%S', time.gmtime(deadline))} UTC "
        f"({total}s); in-pod timeout {plan['margin']}s before it, self-delete grace {plan['grace']}s")
    say(f"secrets    : {', '.join(secrets) or '(none)'} (by reference)")
    say("placement  : " + (", ".join(data_center_ids) if data_center_ids else "any data center")
        + (" (network volumes pin the pod to their own data center)"
           if network_volumes else ""))
    say(f"mounts     : {describe_mounts(plan['body'].get('mounts'))}")
    if dry_run:
        say("dry run: nothing created")
        return 0

    client = client or RunPodClient(api_key or os.environ.get("RUNPOD_API_KEY", ""))
    reg_id = preflight(client, secrets, registry_credential)
    body = dict(plan["body"])
    if reg_id:
        body["registry"] = reg_id
    pod = client.create_pod(body)
    pod_id = pod["id"]
    say(f"created pod {pod_id} in data center {pod.get('dataCenterId') or 'unknown (not yet placed)'} "
        f"({clock() - created:.1f}s; RunPod quotes ${pod.get('cost', 0):.3f}/h)")
    if detach:
        say("detached — not waiting. The pod deletes itself when the job ends or at its deadline.")
        say(f"follow     : python {Path(__file__).name} --follow {pod_id}")
        say(f"stop       : DELETE {API}/v2/pods/{pod_id}")
        return 0

    say("waiting for the job (Ctrl-C detaches; the job keeps going to its deadline)")
    try:
        return follow(client, pod_id, deadline, created_at=created, out=out, clock=clock)
    except KeyboardInterrupt:
        say(f"detached from pod {pod_id}; it deletes itself by {deadline}. "
            f"Re-attach: python {Path(__file__).name} --follow {pod_id}")
        return RC_DETACHED
    except BaseException:
        # follow() terminates the pod on every normal return; an error out of it
        # must not leave a pod running either.
        say(f"launcher error; terminating pod {pod_id}")
        client.terminate(pod_id)
        raise


def follow_existing(pod_id: str, client: RunPodClient, out=None) -> int:
    """Re-attach to a detached job by pod id; the deadline comes from its name."""
    pod = client.get_pod(pod_id)
    if pod is None:
        raise RunPodError(f"pod {pod_id} does not exist (finished, or never created)")
    parsed = parse_pod_name(pod.get("name", ""))
    if not parsed:
        raise RunPodError(f"pod {pod_id} ({pod.get('name')!r}) is not a job pod")
    try:
        return follow(client, pod_id, parsed[1], out=out)
    except KeyboardInterrupt:
        print(f"[runpod] detached from pod {pod_id}", file=out or sys.stdout)
        return RC_DETACHED


def list_jobs(client: RunPodClient, out=None) -> int:
    out = out or sys.stdout
    now = time.time()
    jobs = [(p, parse_pod_name(p.get("name", ""))) for p in client.list_pods()]
    jobs = [(p, d) for p, d in jobs if d]
    if not jobs:
        print("No job pods.", file=out)
    for p, (_, deadline) in jobs:
        left = deadline - now
        state = f"{left / 60:.0f} min to deadline" if left > 0 else f"OVERDUE by {-left / 60:.0f} min"
        print(f"{p['id']}  {p['name']}  {p.get('status')}  ${p.get('cost', 0)}/h  {state}", file=out)
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run a batch job on RunPod (run-then-die)")
    parser.add_argument("--ls", action="store_true", dest="list_jobs",
                        help="List this launcher's job pods with their deadlines, then exit")
    parser.add_argument("--follow", metavar="POD_ID", help="Re-attach to a detached job")
    parser.add_argument("--repo", default=None, help="GitHub repo to clone (owner/repo)")
    parser.add_argument("--ref", default="main", help="Branch / tag / SHA (default: main)")
    parser.add_argument("--hours", type=float, default=None, help="Deadline, in hours from now")
    parser.add_argument("--max-seconds", type=int, default=None,
                        help="Deadline in seconds from now (overrides --hours)")
    parser.add_argument("--gpu", default=None,
                        help="Neutral GPU name (L4, RTX4090, L40S, A100-80GB, H100 [PCIe on RunPod], H100-SXM, H100-NVL, H200, B200; "
                             ":N for N cards) or a RunPod GPU id. Omit for a CPU pod.")
    parser.add_argument("--cpu", type=float, default=None, help="vCPUs (minimum per card on GPU pods)")
    parser.add_argument("--memory", type=int, default=None, help="RAM in MiB (minimum on GPU pods)")
    parser.add_argument("--disk-gb", type=int, default=None, help="Container (scratch) disk in GB")
    parser.add_argument("--image", required=False, default=None, help="Container image")
    parser.add_argument("--secret", action="append", default=None, dest="secrets", metavar="NAME",
                        help=f"RunPod secret to reference (repeatable). Default: "
                             f"{' '.join(DEFAULT_SECRETS)}. --secret '' attaches none.")
    parser.add_argument("--registry-credential", default="auto",
                        help="RunPod registry credential name; 'auto' = ghcr for ghcr.io "
                             "images; '' = none")
    parser.add_argument("--post-clone", default=None, help="Script run after the checkout")
    parser.add_argument("--run", default=None, metavar="CMD", help="The command to run")
    parser.add_argument("--name", default=None, help="Slug for the pod name (default: repo name)")
    parser.add_argument("--network-volume", action="append", default=None, metavar="ID:/path",
                        help=f"Attach a RunPod network volume (repeatable, at most "
                             f"{MAX_NETWORK_VOLUMES}; all in one data center, which pins the pod)")
    parser.add_argument("--global-volume", default=None, metavar="ID:/path",
                        help="Attach one RunPod global volume (no data-center constraint)")
    parser.add_argument("--data-centers", default="north-america",
                        help="Where the pod may run: 'north-america' (default), 'any', or a "
                             "comma-separated list of RunPod data center ids")
    parser.add_argument("--detach", action="store_true", help="Don't wait for the job")
    parser.add_argument("--dry-run", action="store_true", help="Print the plan, create nothing")
    args = parser.parse_args()

    try:
        if args.list_jobs or args.follow:
            c = RunPodClient(os.environ.get("RUNPOD_API_KEY", ""))
            sys.exit(list_jobs(c) if args.list_jobs else follow_existing(args.follow, c))
        if not args.image:
            parser.error("--image is required")
        if args.secrets is None:
            secrets = None
        else:
            secrets = [s for s in args.secrets if s]
        def mount_spec(flag, spec):
            vid, _, path = spec.partition(":")
            if not vid or not path.startswith("/"):
                parser.error(f"{flag} expects ID:/absolute/path, got {spec!r}")
            return vid, path
        vols = dict(reversed(mount_spec("--network-volume", spec))
                    for spec in args.network_volume or [])
        gvol = mount_spec("--global-volume", args.global_volume) if args.global_volume else None
        sys.exit(main(args.repo, args.ref, args.hours, run_cmd=args.run,
                      max_seconds=args.max_seconds, gpu=args.gpu, cpu=args.cpu,
                      memory=args.memory, disk_gb=args.disk_gb, image_base=args.image,
                      secrets=secrets, registry_credential=args.registry_credential or None,
                      post_clone=args.post_clone, network_volumes=vols or None,
                      global_volume=gvol, data_center_ids=args.data_centers, job_name=args.name,
                      detach=args.detach, dry_run=args.dry_run))
    except RunPodError as e:
        print(f"error: {e}", file=sys.stderr)
        sys.exit(2)
