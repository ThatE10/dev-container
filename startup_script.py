"""Backend-neutral builders for the script a launched container runs at start.

Shared by the Modal backend (``claude_code_modal.py``) and the RunPod backend
(``claude_code_runpod.py``). Nothing here imports a provider SDK: these functions
only produce bash text (and a volume slug), so either backend can hand the
result to whatever runs it — a Modal sandbox's ``bash -c``, or a RunPod pod's
entrypoint, which wraps it in a deadline supervisor first.

``claude_code_modal`` re-exports every name defined here, so existing callers
(``claude_code_modal.build_startup`` and friends) keep working unchanged.
"""

# ── Ports (each gets its own Modal HTTPS tunnel, except SSH — see below) ──────
PORT_TERMINAL = 7681   # ttyd web terminal
PORT_CODE     = 8443   # code-server (browser VS Code)
PORT_MARIMO   = 2719   # Marimo
PORT_SSH      = 22     # sshd — forwarded as a raw TCP (unencrypted) tunnel, not HTTPS

# The Claude Code CLI's npm package — installed into the interactive image
# layers and refreshed at start by build_startup (claude_update).
CLAUDE_CODE_PACKAGE = "@anthropic-ai/claude-code"

# Where build_startup writes a batch command before running it. Outside the
# workspace volume on purpose — it's per-launch scratch, not something to
# resurrect on the next sandbox that mounts the same volume.
BATCH_SCRIPT = "/tmp/ccm-batch.sh"


def _shq(s: str) -> str:
    """Single-quote a string for safe interpolation into the startup script."""
    return "'" + str(s).replace("'", "'\\''") + "'"


def split_repo_ref(spec: str, default_ref: str = "main") -> tuple[str, str]:
    """Split an ``owner/repo[@ref]`` spec. Ref defaults to *default_ref*.

    rsplit on '@' so an SSH-style or token-bearing prefix can't confuse it —
    only the last '@' separates the ref.
    """
    if "@" in spec:
        repo, _, ref = spec.rpartition("@")
        if repo and ref:
            return repo, ref
    return spec, default_ref


def clone_block(repo: str, ref: str, clone_dir: str, label: str = "repo") -> list[str]:
    """Bash that clones *repo* at *ref* into *clone_dir*, idempotently.

    Runs at sandbox startup (not image build) so the checkout lands on the
    mounted persistent volume and survives restarts. Only clones once — on a
    persistent volume, later launches just resume the existing checkout.

    init + fetch-by-ref rather than `clone --branch`: `--branch` only accepts a
    branch or tag name, so a pinned commit SHA (what a reproducible batch run
    wants) can't be cloned that way. A shallow `fetch origin <ref>` accepts
    branches, tags *and* SHAs against GitHub, which serves both cases.
    """
    return [
        f'if [ ! -d "{clone_dir}/.git" ]; then',
        f'  CC_REF={_shq(ref)}',
        '  if [ -n "$GH_TOKEN" ]; then',
        f'    CC_URL="https://oauth2:${{GH_TOKEN}}@github.com/{repo}.git"',
        '  else',
        f'    CC_URL="https://github.com/{repo}.git"',
        '  fi',
        f'  mkdir -p "{clone_dir}"',
        f'  if GIT_ASKPASS=echo GIT_TERMINAL_PROMPT=0 sh -c \''
        f'git init -q "$1" && git -C "$1" remote add origin "$2" && '
        f'git -C "$1" fetch -q --depth 1 origin "$3"\' _ "{clone_dir}" "$CC_URL" "$CC_REF"; then',
        # A 40-hex ref is a commit: check it out detached. Anything else is a
        # branch/tag name, so materialise a local branch of that name — an
        # interactive sandbox expects to be *on* the branch it asked for.
        "    if printf '%s' \"$CC_REF\" | grep -qE '^[0-9a-f]{7,40}$'; then",
        f'      git -C "{clone_dir}" checkout -q --detach FETCH_HEAD',
        '    else',
        f'      git -C "{clone_dir}" checkout -q -B "$CC_REF" FETCH_HEAD',
        '    fi',
        f'    echo "[{label}] cloned {repo}@$CC_REF -> {clone_dir} ('
        f'$(git -C "{clone_dir}" rev-parse --short HEAD))"',
        '  else',
        f'    echo "[{label}] ERROR: fetch of {repo}@$CC_REF failed — check the ref '
        f'exists and GH_TOKEN has access" >&2',
        '  fi',
        'else',
        f'  echo "[{label}] {clone_dir} already present (persistent volume) — resuming as-is"',
        'fi',
    ]


def build_startup(base_dir: str, work_dir: str, code_server: bool, marimo: bool, ssh: bool,
                  settings_repo: str | None, settings_branch: str,
                  repo: str | None, ref: str, clone_dir: str | None,
                  post_clone: str | None = None, run_cmd: str | None = None,
                  exit_on_finish: bool = False,
                  extra_repos: list[tuple[str, str, str]] | None = None,
                  extra_env: dict[str, str] | None = None,
                  claude_update: bool = True,
                  restore_claude_credentials: bool = True) -> str:
    """Bash run at sandbox start: restore creds, import secrets, clone the repo
    (idempotent — skipped if already present on a persistent volume), optionally
    sync ~/.claude, bring up sshd, launch VS Code + Marimo in the background.

    Two shapes of sandbox come out of this:

    * **interactive** (``run_cmd=None``) — the historical behaviour. The last
      line is a foreground keep-alive (``exec sshd``, or ``exec ttyd`` with
      ``--no-ssh``) so the sandbox lives until its timeout.
    * **batch** (``run_cmd`` set) — ``run_cmd`` runs in ``work_dir`` with its
      output teed to ``<base_dir>/.last_run.log``. With ``exit_on_finish`` the
      script then exits with the command's status and the sandbox tears itself
      down (Slurm-style: commission, run, die). Without it, the run happens and
      *then* the normal keep-alive takes over — "run it, but leave me a shell to
      poke at the wreckage".

    ``post_clone`` is a repo-provided setup script (path relative to
    ``work_dir``, or absolute) run after the checkout and before anything else —
    the hook this launcher previously lacked, for things like linking a venv or
    an artifacts mount into the tree.

    ``extra_repos`` is a list of ``(repo, ref, dir)`` checked out beside the
    primary one; ``extra_env`` is exported both into this script and into
    ``~/.bashrc``, so an interactive shell or an agent started later sees it too.

    ``claude_update`` refreshes the Claude Code CLI to the latest npm release at
    startup (see the note inline); pass ``False`` for a launch that must run
    exactly the image's copy.

    ``restore_claude_credentials`` writes ``$CLAUDE_CREDENTIALS`` to
    ``~/.claude/.credentials.json`` (the default, what a Modal sandbox wants);
    a batch job that runs no Claude Code — the RunPod backend's jobs — passes
    ``False`` rather than leave an empty credentials file behind.
    """
    lines = [f'mkdir -p "{base_dir}" ~/.claude']
    if restore_claude_credentials:
        # Credentials: raw JSON blob from the macOS Keychain. On Linux without a
        # keychain, Claude Code falls back to ~/.claude/.credentials.json.
        lines.append("printf '%s' \"$CLAUDE_CREDENTIALS\" > ~/.claude/.credentials.json")
    lines += [
        # gh CLI / import-secrets.sh only check GITHUB_TOKEN; a github-secret that
        # exports GH_TOKEN would otherwise silently skip `gh auth login`.
        'export GITHUB_TOKEN="${GITHUB_TOKEN:-${GH_TOKEN:-}}"',
        'export GH_TOKEN="${GH_TOKEN:-${GITHUB_TOKEN:-}}"',
        # dev-container base ships this importer; slim doesn't (|| true keeps going).
        # Among other things this turns MODAL_TOKEN_ID/MODAL_TOKEN_SECRET into
        # ~/.modal.toml, which is what lets an agent inside the sandbox drive
        # Modal itself.
        "([ -x /opt/scripts/import-secrets.sh ] && /opt/scripts/import-secrets.sh || true)",
    ]

    if claude_update:
        # The image layer that installs Claude Code is cached by Modal on its
        # command text, so without a pin it freezes at whatever npm served the
        # first time the layer was built — a sandbox launched months later
        # still gets that release. Refresh at startup instead: the layer keeps
        # the sandbox usable offline, this keeps it current. Best-effort, so a
        # registry outage never blocks a launch; skipped where npm is absent
        # (a batch image without the interactive layers).
        lines += [
            'if command -v npm > /dev/null 2>&1; then',
            f'  if npm install -g {CLAUDE_CODE_PACKAGE}@latest > /tmp/claude-update.log 2>&1; then',
            '    echo "[claude] Claude Code updated to $(claude --version 2>/dev/null || echo unknown)"',
            '  else',
            '    echo "[claude] WARNING: could not update Claude Code (see /tmp/claude-update.log)'
            ' — keeping the image\'s copy" >&2',
            '  fi',
            'fi',
        ]

    # Exported here for the startup script *and* appended to ~/.bashrc, because
    # the thing that usually needs these is an agent or a shell started later —
    # long after this script's environment is gone.
    for key, value in (extra_env or {}).items():
        lines.append(f'export {key}={_shq(value)}')
        lines.append(
            f'grep -qxF "export {key}={value}" ~/.bashrc 2>/dev/null '
            f'|| echo "export {key}={value}" >> ~/.bashrc')

    if (repo and clone_dir) or extra_repos:
        lines.append("git config --global advice.detachedHead false")

    if repo and clone_dir:
        lines += clone_block(repo, ref, clone_dir, label="repo")

    # Side-by-side checkouts, cloned next to the primary one under base_dir.
    # The usual reason is a tool the agent inside needs to *run*, not just read
    # — see --with-launcher, which puts this launcher's own source here so an
    # agent in the sandbox can commission further sandboxes.
    for extra_repo, extra_ref, extra_dir in (extra_repos or []):
        lines += clone_block(extra_repo, extra_ref, extra_dir, label="extra-repo")

    if post_clone:
        # Relative paths resolve inside the checkout, so a repo can ship its own
        # setup script and name it as `--post-clone scripts/setup.sh`.
        path = post_clone if post_clone.startswith("/") else f"{work_dir}/{post_clone}"
        lines += [
            f'if [ -f {_shq(path)} ]; then',
            f'  echo "[post-clone] running {post_clone}"',
            f'  ( cd {_shq(work_dir)} && bash {_shq(path)} ) '
            f'|| echo "[post-clone] WARNING: {post_clone} exited non-zero" >&2',
            'else',
            f'  echo "[post-clone] WARNING: {post_clone} not found — skipping" >&2',
            'fi',
        ]

    if ssh:
        lines += [
            "mkdir -p /var/run/sshd",
            "ssh-keygen -A > /dev/null 2>&1 || true",  # idempotent: skips existing host keys
            'if [ -n "${SSH_PUBLIC_KEY:-}" ]; then',
            '  mkdir -p /root/.ssh && chmod 700 /root/.ssh',
            '  touch /root/.ssh/authorized_keys',
            '  grep -qxF "$SSH_PUBLIC_KEY" /root/.ssh/authorized_keys'
            ' || printf \'%s\\n\' "$SSH_PUBLIC_KEY" >> /root/.ssh/authorized_keys',
            '  chmod 600 /root/.ssh/authorized_keys',
            '  echo "[ssh] public key installed"',
            'fi',
            'if [ -n "${SSH_PASSWORD:-}" ]; then',
            '  printf \'root:%s\' "$SSH_PASSWORD" | chpasswd',
            "  sed -i 's/^#\\?PasswordAuthentication.*/PasswordAuthentication yes/'"
            " /etc/ssh/sshd_config",
            '  echo "[ssh] password auth enabled"',
            'fi',
            'if [ -z "${SSH_PUBLIC_KEY:-}" ] && [ -z "${SSH_PASSWORD:-}" ]; then',
            '  echo "[ssh] WARNING: no SSH_PUBLIC_KEY or SSH_PASSWORD — sshd will start'
            ' but no login will succeed." >&2',
            'fi',
        ]

    if settings_repo:
        # Make ~/.claude a checkout of the settings repo and keep it fresh.
        # Best-effort: failures never block startup.
        lines += [
            f'CS_REPO="{settings_repo}"',
            f'CS_BRANCH="{settings_branch}"',
            'if [ -n "$GH_TOKEN" ]; then '
            'CS_URL="https://oauth2:$GH_TOKEN@github.com/$CS_REPO.git"; '
            'else CS_URL="https://github.com/$CS_REPO.git"; fi',
            'git config --global --add safe.directory ~/.claude 2>/dev/null || true',
            'if [ ! -d ~/.claude/.git ]; then '
            'T=$(mktemp -d); '
            'if git clone -q --branch "$CS_BRANCH" --no-checkout "$CS_URL" "$T/r" 2>/dev/null; then '
            'mv "$T/r/.git" ~/.claude/.git && git -C ~/.claude checkout -f "$CS_BRANCH" 2>/dev/null '
            '&& echo "[claude-settings] cloned $CS_REPO"; fi; rm -rf "$T"; fi',
            # Re-point origin + branch on EVERY launch, not just the first clone,
            # so changing --claude-settings-repo/--claude-settings-branch on a
            # reused --volume-name actually takes effect instead of silently
            # sticking to whatever origin/branch this volume's ~/.claude was
            # first populated with.
            'if [ -d ~/.claude/.git ]; then '
            'git -C ~/.claude remote set-url origin "$CS_URL" 2>/dev/null '
            '|| git -C ~/.claude remote add origin "$CS_URL" 2>/dev/null; '
            'git -C ~/.claude fetch -q origin "$CS_BRANCH" 2>/dev/null '
            '&& git -C ~/.claude checkout -q -B "$CS_BRANCH" "origin/$CS_BRANCH" 2>/dev/null '
            '&& echo "[claude-settings] synced ~/.claude to $CS_REPO@$CS_BRANCH" '
            '|| echo "[claude-settings] WARNING: could not sync $CS_REPO@$CS_BRANCH'
            ' (keeping existing checkout)" >&2; fi',
        ]

    if code_server:
        lines.append(
            f"code-server --auth none --bind-addr 0.0.0.0:{PORT_CODE} "
            f"--disable-telemetry {work_dir} > /tmp/code-server.log 2>&1 &"
        )
    if marimo:
        lines.append(
            f"( cd {work_dir} && marimo edit --headless --host 0.0.0.0 "
            f"--port {PORT_MARIMO} --no-token > /tmp/marimo.log 2>&1 ) &"
        )

    if run_cmd:
        # The command is written to a file via a quoted heredoc rather than
        # interpolated into a command line: the delimiter being quoted means
        # bash copies the body through verbatim (no expansion at *write* time,
        # while the script still expands normally when it runs), so arbitrary
        # quoting in run_cmd can't break out into the startup script.
        lines += [
            f"cat > {BATCH_SCRIPT} <<'CCM_BATCH_EOF'",
            run_cmd,
            "CCM_BATCH_EOF",
            "set -o pipefail",
            f'echo "[batch] running in {work_dir}"',
            f'( cd {_shq(work_dir)} && bash {BATCH_SCRIPT} ) 2>&1 '
            f'| tee {_shq(base_dir + "/.last_run.log")}',
            "CCM_RC=${PIPESTATUS[0]}",
            'echo "[batch] exit=$CCM_RC"',
        ]
        if exit_on_finish:
            # Ends the only foreground process, so Modal tears the sandbox down
            # and stops billing. The exit status becomes the sandbox's.
            lines.append('exit "$CCM_RC"')
        else:
            lines.append('echo "[batch] --exit-on-finish not set — '
                         'holding the sandbox open for inspection"')

    # Exactly one process stays in the foreground to keep the sandbox alive.
    # sshd is the default (more stable than the ttyd terminal or `modal shell`
    # for long-running work) — ttyd still runs in the background for the
    # browser terminal. With --no-ssh, ttyd takes over the foreground instead.
    # A batch run that exits on finish deliberately has no keep-alive at all.
    if not (run_cmd and exit_on_finish):
        if ssh:
            lines.append(f"ttyd -W -p {PORT_TERMINAL} bash > /tmp/ttyd.log 2>&1 &")
            lines.append(f"exec /usr/sbin/sshd -D -e -p {PORT_SSH}")
        else:
            lines.append(f"exec ttyd -W -p {PORT_TERMINAL} bash")
    return "\n".join(lines)


def volume_slug(raw: str | None) -> str:
    """Normalize a volume-name (or --repo / 'default' fallback) into a slug.

    Lowercases, turns every non-alphanumeric character (including the '/' in
    'owner/repo') into '-', collapses the resulting runs, and trims stray
    dashes. Modal Volume names allow [A-Za-z0-9._-]; we stick to alphanumerics
    and single dashes for readability. Empty/blank input falls back to 'default'.
    """
    slug = (raw or "").strip().lower()
    slug = "".join(c if (c.isalnum() or c == "-") else "-" for c in slug)
    while "--" in slug:
        slug = slug.replace("--", "-")
    return slug.strip("-") or "default"
