# Dev Container

A GPU dev container you can **spin up, code in from your browser, save, and
relaunch later with everything intact** — your project files, editor extensions,
installed packages, shell history, and Claude Code setup.

Built on `vllm/vllm-openai` (PyTorch + CUDA kernels prebuilt) with **VS Code in
the browser (code-server)**, JupyterLab, Marimo, vLLM, and the Claude Code CLI.

---

## Requirements

- Docker + Docker Compose v2
- An **NVIDIA GPU** with the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html)
  (the container reserves a GPU and won't start without one)

## Quick start

```bash
cp .env.example .env      # then fill in the values you need
make up                   # build/start in the background
```

Open **http://localhost:8443** → full VS Code in your browser, already pointed at
your workspace.

Stop when you're done:

```bash
make down                 # container is removed; your context is kept
```

Come back later with `make up` — your project, extensions, and history are all
still there.

Run `make help` to see every command (`up`, `down`, `shell`, `logs`, `rebuild`,
`new`, `status`, …).

## Start a new project

```bash
make new NAME=my-project
```

Creates `workspace/my-project/` with a git repo and a `.venv`. Open it in VS Code
at http://localhost:8443 and start coding. Install project deps into the venv:

```bash
cd /root/workspace/my-project
source .venv/bin/activate
pip install <whatever>
```

Because `./workspace` is a **host bind mount**, everything under it — including
each project's `.venv` — lives on your machine and persists automatically.

## What persists (and what doesn't)

Everything you care about survives `make down` **and** a full `make rebuild`:

| Persisted                                   | Where it's stored            |
| ------------------------------------------- | ---------------------------- |
| Project code + per-project `.venv`s         | `./workspace` (host bind)    |
| VS Code extensions & settings               | `dev-local` volume           |
| `pip install --user` packages, `~/.local/bin` | `dev-local` volume         |
| Shell history                               | `dev-local` volume           |
| Claude Code config & chat history           | `claude-data` volume         |
| Downloaded model weights (HuggingFace)      | `hf-cache` volume            |

**Not** persisted (rebuilt from the image each time): system packages installed
at runtime with `apt-get`, and any files written outside the paths above. To make
a system-level change stick, add it to the `Dockerfile` and `make rebuild`.

> **Tip:** install Python packages you want to keep with `pip install --user`
> (goes to the persisted `dev-local` volume) or into a project `.venv` under
> `./workspace`. A bare `pip install` writes into the image layer and is lost on
> rebuild.

## Ports

| Port | Service                              | URL / usage                         |
| ---- | ------------------------------------ | ----------------------------------- |
| 8443 | code-server (browser VS Code)        | http://localhost:8443               |
| 2222 | SSH                                  | `ssh root@localhost -p 2222`        |
| 8888 | JupyterLab                           | run `jupyter lab` in the container  |
| 2719 | Marimo                               | run `marimo edit` in the container  |
| 8080 | vLLM OpenAI-compatible API / general | run the vLLM server in the container|

code-server auto-starts; the others you launch from a terminal (in VS Code or
over SSH) when you need them.

## Security note

By default the browser VS Code runs with **auth disabled** and binds to all
interfaces, matching the JupyterLab setup — fine on `localhost` or behind an SSH
tunnel. If the host is reachable by others, set a password in `.env`:

```bash
CODE_SERVER_PASSWORD=some-strong-password
```

Or tunnel instead of exposing the port: `ssh -N -L 8443:localhost:8443 root@host -p 2222`.

## Global Claude Code settings

On start, the container syncs a settings repo into `~/.claude` so your Claude
Code **agents, hooks, skills, and memory are versioned and auto-updated** — the
same setup follows you into every container. On first run it checks out the repo
into `~/.claude`; on every start after that it `git pull`s the latest. Your
credentials and session state are gitignored by that repo and never touched.

Configure it in `.env` (defaults shown):

```bash
CLAUDE_SETTINGS_REPO=ThatE10/claude-code-settings   # owner/repo or URL; blank = off
CLAUDE_SETTINGS_BRANCH=main
CLAUDE_SETTINGS_SYNC=1                               # 0 disables syncing
```

Private settings repos work too — the sync uses your `GITHUB_TOKEN` when the
repo is given as `owner/repo`.

## Run on Modal (no local GPU)

Launch the same surfaces — SSH, browser VS Code, Marimo, and a web terminal
with `claude` pre-authenticated — on [Modal](https://modal.com) instead of your
own hardware. Each gets its own tunnel URL, and (unlike a bare Modal sandbox)
the workspace, `~/.claude`, and `~/.local` persist on Modal Volumes across
restarts, so it behaves like a real preconfigured GPU VM you can stop and
resume. One-time setup is in [`SETUP.md`](SETUP.md).

The easiest way in is the interactive launcher, which saves presets
(GPU/CPU/RAM/repo + VS Code / Marimo / settings-repo) sorted by how often you
use them:

```bash
python launch.py            # pick or create a preset
python launch.py --list     # show saved presets
python launch.py --volumes  # show storage volumes and which presets share them
```

Or call the underlying script directly:

```bash
python claude_code_modal.py --repo owner/repo --gpu A100-80GB
python claude_code_modal.py --image slim --no-marimo      # fast CPU box, VS Code only
```

### What the two base images carry

`--image slim` is Debian slim plus the same shell tooling the full image's
Dockerfile installs — `tmux`, `htop`, `vim`, `nano`, `wget`, `unzip`, `curl`,
`git` — and the `scripts/` directory at `/opt/scripts`, so `import-secrets.sh`
runs there too. What it lacks is torch, CUDA and the vLLM stack: pick it for
a cheap CPU box, not for anything that loads a model. The built-in
`cpu-small` preset uses it.

### Keeping Claude Code current

Modal caches each image layer by its command text, so the layer that runs
`npm install -g @anthropic-ai/claude-code` is built once and reused for every
later launch — it is never re-run when a new release ships, and a sandbox
launched months later would still carry the release npm served the first
time. The startup script therefore refreshes the CLI to `@latest` on every
interactive launch (a few seconds; best-effort, so a registry outage never
blocks a start — the image's copy stays in place and a warning is printed).
Pass `--no-claude-update` to run exactly the image's copy. A run-then-die
batch job has no CLI to refresh and skips the step.

### Finding a running sandbox again

The SSH command and tunnel URLs are printed once, at launch. If that terminal
is gone, ask:

```bash
python claude_code_modal.py --ls
```

which lists every *running* sandbox with its `ssh` command, service URLs, and
the `modal shell` / `modal container stop` equivalents — all re-derived live,
so it works no matter how long ago you launched. Finished sandboxes are hidden
(a run-then-die job leaves plenty). A batch job with no ports still appears,
since `modal shell` is the only way into one.

The plain Modal CLI covers the same ground more coarsely: `modal app list`,
`modal container list`, `modal shell <id>`.

### Batch jobs (run-then-die)

A dev box you leave running bills for the GPU whether or not it's computing.
When the unit of work is a *job* rather than a session, `--run` executes a
command in the checkout instead of parking on a shell, and `--exit-on-finish`
tears the sandbox down the moment it's done — commission, run, die:

```bash
python claude_code_modal.py \
  --repo owner/repo --ref 1a2b3c4 --gpu L40S \
  --run 'python train.py --config configs/big.yaml' \
  --exit-on-finish
```

The launcher blocks until the job ends and exits with the command's status, so
it composes with shell `&&` and CI. Notes:

- `--exit-on-finish` turns off VS Code, Marimo and SSH — a sandbox that dies
  with the job has no use for them, and there'd be no tunnels to print. Pass
  `--run` *without* it to run the command and then keep the box up for
  inspection, services and all.
- `--detach` returns as soon as the job is launched instead of waiting.
- Output is teed to `<workspace>/.last_run.log`; `modal container logs <id>`
  works too.
- `--ref` accepts a **commit SHA** as well as a branch or tag, which is what a
  reproducible run wants.
- `--post-clone scripts/setup.sh` runs a repo-provided script after the
  checkout and before the command — for linking a venv, wiring up a mount, or
  any other project-specific preparation.
- `--mount NAME:/path` mounts an extra Modal Volume, e.g. a results volume
  shared by every job. Use a path *outside* `/root/workspace` — volumes are not
  mounted inside one another.

Parallel jobs must not share a workspace volume (concurrent writers race).
Give each `--volume-name` of its own, or `--no-persist` and keep only the
shared results mount.

### Agents that launch their own containers

An agent working inside a sandbox often needs to commission *more* sandboxes —
to run a GPU job, fan a sweep out, or rebuild something on bigger hardware. It
can't, unless it has this launcher's source and Modal credentials.
`--with-launcher` gives it both:

```bash
python claude_code_modal.py --repo ThatE10/rspd-dev --with-launcher
```

That clones `ThatE10/dev-container` to `<workspace>/dev-container`, attaches
the Modal secret (`--modal-secret`, default `modal-secret`, holding
`MODAL_TOKEN_ID` / `MODAL_TOKEN_SECRET`), and exports `$DEV_CONTAINER_DIR` —
into the shell *and* `~/.bashrc`, since the consumer is usually a process
started long after launch. On the `dev-container` base image,
`import-secrets.sh` then turns those tokens into `~/.modal.toml`.

**It does not always land, and the failure looks like a missing credential
rather than a plumbing gap** — see the next section before concluding the
secret is wrong.

The checkout lands *beside* the main one rather than inside it, which is what
a sibling tool expects: RSPD's `modal_experiment.py` looks for the launcher at
`<its repo>/../dev-container`, and the primary checkout is `<workspace>/code`,
so the paths line up with nothing to configure.

`--extra-repo owner/repo[@ref]` is the general form (repeatable) for any other
side-by-side checkout. Both accept a pinned ref.

**Create the secret first**, or the launch fails:

```bash
modal secret create modal-secret \
    MODAL_TOKEN_ID=ak-... MODAL_TOKEN_SECRET=as-...
```

A Modal *Secret* is a named, server-side object, and it is **not** the same as
the local CLI credentials `modal token set` writes — having run `modal token
set` does not create it. That is the easy thing to conflate, so the launcher
catches the missing-secret error and says so rather than surfacing an SDK
traceback. Pass `--modal-secret ''` to skip the secret if credentials reach the
sandbox some other way.

Credentials that let a sandbox create more sandboxes are worth scoping
deliberately — an agent holding them can spend money on GPUs. Prefer a token
with the access you actually want the agent to have, and rotate it if it ever
lands somewhere it shouldn't.

### When `modal` says "Token missing" inside the sandbox

The secret was almost certainly attached and the token almost certainly
arrived. Modal injects a secret's values as environment variables **on the
container's main process**, and two things routinely stop them reaching the
shell an agent actually runs in:

- **The shell is not a child of that process.** An `ssh` session, or a pane in
  a `tmux` server started later, gets a fresh login environment. Check for
  `SSH_CLIENT` / `TMUX` in `env` — if they are set and `MODAL_TOKEN_ID` is not,
  this is what happened.
- **The sandbox predates the slim fix.** `import-secrets.sh` used to live in
  the `dev-container` base image only; the startup script calls it with
  `|| true`, so on `slim` it was skipped silently and `~/.modal.toml` was never
  written. The launcher now bakes `scripts/` into the slim image as well, so a
  sandbox launched from current `main` runs it on both bases.

Neither means the secret is misconfigured, and neither needs a new token.
Recover it from the container's own environment:

```bash
# 1. Confirm the shell is missing them
env | grep '^MODAL_TOKEN' || echo "not in this shell"

# 2. They are on PID 1, where Modal injected them
tr '\0' '\n' < /proc/1/environ | grep '^MODAL_TOKEN'

# 3. Persist. This form never prints the secret.
modal token set \
  --token-id     "$(tr '\0' '\n' < /proc/1/environ | sed -n 's/^MODAL_TOKEN_ID=//p')" \
  --token-secret "$(tr '\0' '\n' < /proc/1/environ | sed -n 's/^MODAL_TOKEN_SECRET=//p')" \
  --profile default --activate

# 4. Verify
modal volume list
```

Step 3 alone is enough. Two things about it are worth knowing:

- **Use `modal token set`, not `export`.** An agent's shell state does not
  survive between tool calls, so an exported variable is gone by the next
  command. `~/.modal.toml` is on disk and persists for the life of the sandbox.
- **An agent may be blocked from reading `/proc/1/environ`.** Harnesses that
  guard credential access will refuse it, correctly — the agent is scanning
  another process's environment for secrets. It needs the user to approve that
  specific command, or the user can run steps 2-3 in another pane themselves.

`modal token new` is not an option here: it opens a browser.

### Persistent storage on Modal

Presets launched through `launch.py` are **persistent by default** — the same
context that survives `make down` locally now survives a Modal sandbox
shutdown too. Each preset is backed by a named set of Modal Volumes mirroring
the Docker volumes above:

| Persisted                                     | Mounted at              | Scope |
| --------------------------------------------- | ----------------------- | ----- |
| Project code + per-project `.venv`s           | `/root/workspace`       | per `--volume-name` |
| code-server extensions/settings, shell history, `pip install --user` | `/root/.local` | per `--volume-name` |
| Claude Code config & chat history             | `/root/.claude`         | per `--volume-name` |
| Downloaded model weights (HuggingFace)        | `/root/.cache/huggingface` | **shared, always mounted** |

The first three are what `--no-persist` turns off. The model cache is
deliberately not among them: it holds downloaded weights rather than
per-sandbox state, so it mounts even for an ephemeral box — otherwise every
run-then-die job would re-fetch tens of GB, which rather defeats the point of
cheap disposable containers. Skip it with `--hf-cache-volume ''`.

The volume name defaults to the preset name, so relaunching the same preset
restores its state — but presets and volumes are decoupled. Creating a preset
opens a volume picker listing every volume your presets already use, so two
presets can share one set of storage volumes; append `v` to a menu choice
(e.g. `1v`) to relaunch a preset on a different volume — one-off, or saved
back to the preset. Modal commits these volumes in the background and on
shutdown, so a session that hits its timeout still keeps its work. (Don't run
two sandboxes on the same volume at once — concurrent writers race.)

With `claude_code_modal.py` directly, storage is persistent by default (keyed by
`--volume-name`, falling back to the repo name); pass `--no-persist` for a
throwaway box:

```bash
python claude_code_modal.py --volume-name my-box --gpu A100-80GB   # resume with the same name
python claude_code_modal.py --no-persist --image slim             # ephemeral
```

## Batch jobs on RunPod

`claude_code_runpod.py` is a second backend for the same run-then-die job: it
creates a RunPod pod, clones the repo at a pinned ref, runs the post-clone
step and the command (the startup script is the same `startup_script.py` the
Modal backend uses), reports the exit status and deletes the pod. It is batch
only — interactive sessions stay on Modal. Only the standard library is used.

```bash
export RUNPOD_API_KEY=...            # read from the environment, never a flag
# In a Claude cloud environment whose network secret adds the credential for
# api.runpod.io, leave the key unset and say so explicitly instead:
#   export RUNPOD_AUTH_VIA_PROXY=1
python claude_code_runpod.py \
  --repo owner/repo --ref 1a2b3c4 --gpu L40S --hours 4 --disk-gb 100 \
  --image ghcr.io/owner/runtime:latest \
  --run 'python train.py --config configs/big.yaml'
python claude_code_runpod.py ... --data-centers US-IL-1 \
  --network-volume <id>:/volumes/data --global-volume <id>:/volumes/cache
python claude_code_runpod.py ... --dry-run      # the plan and the price, nothing created
python claude_code_runpod.py --ls               # job pods and their deadlines
python claude_code_runpod.py --follow <pod-id>  # re-attach after --detach or Ctrl-C
```

**Every pod has a deadline**, from `--hours` (fractions allowed) or
`--max-seconds`; there is no way to launch without one. It is enforced three ways:

1. *In the pod.* The command runs under `timeout`, killed shortly before the
   deadline. Whatever happens — success, failure, timeout — the pod then records
   the exit status on its own disk and deletes itself through the API with the
   pod-scoped `RUNPOD_API_KEY` RunPod injects into every pod (it can read and
   delete only its own pod). The job itself never sees that key. RunPod
   restarts a container whose main process exits, so the in-pod supervisor
   never exits and never runs the job twice: a restarted container finds the
   record and goes straight back to deleting the pod.
2. *By the launcher, while attached.* It deletes the pod when the job reports,
   when the pod dies, on any launcher error, and if the pod outlives its
   deadline. Ctrl-C only detaches (exit 130); the job runs on to its deadline.
3. *In the pod's name*: `job-<slug>--dl<unix-epoch-seconds-UTC>`, e.g.
   `job-eval-gemma4-baseline--dl1765100000`, so a watchdog can find and kill
   an overdue pod with no other state.

**Exit status.** RunPod's log-stream endpoint refused this account's key (403)
for the whole life of a pod, so the launcher follows the job's log and reads
its exit record through `POST /v2/pods/{id}/exec`. It exits with the job's
status, `124` if the job hit its deadline, `125` if the pod died or restarted
without reporting, and never `0` without having read a `0` from the pod.

**Secrets are passed by reference.** The pod's environment holds placeholders
such as `GH_TOKEN={{ RUNPOD_SECRET_github_token }}` that RunPod fills in at
boot. Defaults are `github_token` and `hf_token`; `--secret wandb_api_key` adds
W&B, `--secret ''` attaches none. Private `ghcr.io` images are pulled with the
registry credential named `ghcr`. A missing secret or credential stops the
launch before any pod exists, with the exact name to add (RunPod console:
Settings > Secrets, and Settings > Container Registry Auth).

**Sizing.** GPU names are the neutral ones from `gpus.py` (`L40S`, `H100:2`,
`H100-SXM`, ...). `H100` is the cheapest 80 GB H100 on each backend: the SXM
card on Modal, the PCIe card on RunPod; name `H100-SXM` for the SXM card. On
RunPod the GPU price includes CPU and memory, and `--cpu` / `--memory` become per-card placement minimums. Without a GPU, the
smallest CPU flavor and power-of-two vCPU count covering `--cpu`, `--memory`
and `--disk-gb` is chosen. `--disk-gb` is the scratch disk (default 100 GB on
GPU pods, 20 GB on CPU pods). Pods are always on secure cloud.

**Placement.** Pods go to RunPod's North American data centers by default
(`NORTH_AMERICA_DATA_CENTERS`): jobs download their model on every run, and a
61 GiB download took about 2 minutes in US-CA-2 against 15 in EUR-IS-1.
`--data-centers any` lifts the constraint; `--data-centers US-TX-3,US-CA-2`
names the allowed ones. The plan prints the list, and the launcher prints the
data center the pod landed in; inside the pod RunPod sets `RUNPOD_DC_ID`.

**Volumes.** `--network-volume ID:/path` (repeatable, at most four) mounts
RunPod network volumes; they must all live in one data center, which pins the
pod there, so name that data center with `--data-centers`. `--global-volume
ID:/path` mounts one global volume, which has no data-center constraint and
combines with network volumes. The launcher refuses a fifth network volume, a
volume named twice, a relative path, or two paths of which one contains the
other; the plan prints every mount. Without a volume everything lives on the
container disk and dies with the pod.

**Deadlines in fractions of an hour.** `--hours 0.67` is accepted; the
deadline is rounded up to whole seconds (2412 s here), never down to zero.

## Secrets

`make up` reads `.env`. Populate only what you use — SSH auth, `HF_TOKEN`,
`ANTHROPIC_API_KEY`, `CLAUDE_CREDENTIALS`, `CLAUDE_SETTINGS_REPO`, Modal, W&B,
GitHub. See [`.env.example`](.env.example) for the full list and where to get
each value.

## Reset your context

To wipe the persisted editor/tool/Claude context (but keep your `./workspace`
code):

```bash
make clean-context
```
