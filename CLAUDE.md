# CLAUDE.md — rules for the dev-container launcher

This repository starts the machines that research jobs run on. It is one of the
core things that should be monitored and used with care: a mistake here
launches paid GPUs that nobody stops, leaks a key, or makes the watchdog unable
to find what it must kill. Read this before changing or running anything.

## What it is

- **`claude_code_modal.py`** — the Modal backend: interactive GPU dev boxes
  (VS Code, Marimo, SSH; `launch.py` is the preset picker for them) and
  run-then-die batch jobs (`--run … --exit-on-finish`).
- **`claude_code_runpod.py`** — the RunPod backend, batch jobs only: create a
  secure-cloud pod, clone a repository at a pinned ref, run the post-clone step
  and the command, report the exit status, delete the pod. Standard library
  only.
- **`startup_script.py`** — the clone-and-run script both backends put in the
  machine (`build_startup`, `clone_block`).
- **`gpus.py`** — backend-neutral GPU names (`L40S`, `H100:2`, `H100-SXM`) and
  what each backend calls them, with RunPod's list prices.
- `Dockerfile`, `docker-compose.yml`, `Makefile`, `scripts/` — the local and
  Modal dev-box image.

Its main caller is the research repository `ThatE10/rspd-dev`, whose
`infra/modal_experiment.py` hands a resolved preset to
`claude_code_modal.main()` or `claude_code_runpod.main()` and whose tests check
that its `infra/modal_presets.yaml` `gpus:` table equals `gpus.GPU_TABLE`.
`ThatE10/workspace-manager` (`tools/naming.py`, `tools/watchdog.py`) finds and
kills pods by the names this repository gives them. A change to an interface
here is a change to those repositories too.

**Backends.** RunPod is where jobs are moving. Modal remains until the Modal
account is closed, then its backend is removed. `README.md` documents both;
"Batch jobs on RunPod" is the RunPod reference.

## Conventions other tools depend on

Do not change these casually; each has a reader elsewhere.

- **Pod name `job-<slug>--dl<deadline>`**, the deadline in Unix seconds UTC
  (`pod_name()`, `POD_NAME_RE`). The workspace-manager watchdog parses it with
  `tools/naming.py` and terminates a pod past its deadline or finished. The slug
  never contains `--`. Changing the format means changing `naming.py` (and its
  tests) in the same piece of work, and both landing before any pod uses it.
- **Every pod has a deadline**, and there is no way to launch without one
  (`--hours` or `--max-seconds`, required and positive). It is enforced in the
  pod (`timeout`, then the pod deletes itself with its own pod-scoped key), by
  the attached launcher, and through the name. Keep all three.
- **Exit status.** The launcher exits with the job's status and never 0 without
  having read a 0 from the pod; `124` past the deadline, `125` when the pod died
  or restarted without reporting, `130` when detached. The research repository's
  rules and skills explain these codes to agents.
- **Secrets by reference only.** Pod environment holds
  `{{ RUNPOD_SECRET_<name> }}` placeholders that RunPod fills at boot; defaults
  `github_token` and `hf_token` (`wandb_api_key` optional), and the private image
  is pulled with the registry credential `ghcr`. The API key is read from
  `RUNPOD_API_KEY`, never from a flag.
- **Placement**: North American data centers by default, because downloads
  are fast there. A mounted network volume pins the pod to that volume's data
  center.
- **Volumes**: `--network-volume ID:/path` (at most four, all in one data
  center) and one `--global-volume ID:/path`; `volume_mounts()` refuses what
  RunPod would reject. Which volumes exist and where they mount is `rspd-dev`'s
  business (`volumes:` in its `infra/modal_presets.yaml`), not this
  repository's.
- **GPU names**: `gpus.GPU_TABLE` and `rspd-dev`'s `infra/modal_presets.yaml`
  `gpus:` table must stay identical. `H100` is the cheapest 80 GB H100 on each
  backend (PCIe on RunPod, SXM on Modal); `H100-SXM` names the SXM card.

## Never

- Launch a pod or sandbox without a deadline, or add a code path that can.
- Pass a secret by value: no key in a flag, a pod environment value, a log line,
  a commit or a printed URL.
- Change the pod-name convention without changing
  `workspace-manager/tools/naming.py` with it.
- Create pods by hand or outside this launcher, or leave one running.
- Run a real launch to test a change. Use `--dry-run` (prints the plan and the
  price, creates nothing) and the unit tests; a live check costs money and is
  the user's call.
- Change `Dockerfile` or the requirements without rebuilding and saying so; the
  research runtime image is built elsewhere (`rspd-dev`'s `infra/docker/`).

## Working here

Branch, commit, push; never push to `main` directly, never force-push. Every
commit an agent makes ends with the trailer
`Co-Authored-By: Ethan <ethan@e-10.net>`, beside the attribution trailers the
session itself adds. Run the tests before every push:

```bash
python3 -m pytest -q
```

The tests mock RunPod's HTTP layer and Modal; they need only `pytest` (and
create nothing). When a change touches `gpus.py`, the startup script or the
`main()` signatures, also run `rspd-dev`'s launcher tests against this checkout:

```bash
cd <rspd-dev checkout>
DEV_CONTAINER_DIR=<this checkout> python3 -m pytest -q \
    tests/test_modal_experiment.py tests/test_push_results.py tests/test_modal_cost.py
```
