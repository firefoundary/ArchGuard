"""
tools.py
--------
smolagents-compatible @tool functions used by the agent pipeline:
 
1. search_arch_ecosystem      - scoped web search against Arch-relevant
                                 domains (bbs.archlinux.org,
                                 archlinux.org/news, reddit.com/r/archlinux,
                                 github.com, etc.)
2. read_config_file           - read-only access to a fixed set of safe
                                 config directories, so the agent can see
                                 the user's actual setup instead of
                                 guessing. Refuses credential-shaped files
                                 (SSH keys, GPG, shadow, .env, etc.)
                                 regardless of location.
3. run_diagnostic_check       - a WHITELIST dispatcher for read-only
                                 system diagnostics (journalctl, systemd
                                 unit verification, pacman file integrity,
                                 shell/python syntax checks). The model
                                 picks a check_name from a fixed set; it
                                 never assembles its own command string.
                                 Several checks report exact file:line
                                 references for config/syntax errors.
4. request_system_permission  - the safety gate for anything that WOULD
                                 mutate state. This is the ONLY sanctioned
                                 path from "the AI decided to run
                                 something" to a human actually approving
                                 it. Nothing in this codebase should call
                                 subprocess to run a system-mutating
                                 command without going through this gate
                                 first. (read_config_file and
                                 run_diagnostic_check don't need it - they
                                 can't mutate anything by design.)
"""
 
import logging
import re
import subprocess
import time
from pathlib import Path
 
from smolagents import tool
 
try:
    # `duckduckgo-search` was frozen and renamed to `ddgs` by its
    # maintainer in mid-2025. We prefer the actively-maintained package
    # but fall back to the legacy import name so this still works on
    # older environments that only have duckduckgo-search installed.
    from ddgs import DDGS
except ImportError:  # pragma: no cover - environment-dependent fallback
    from duckduckgo_search import DDGS  # type: ignore
 
logger = logging.getLogger("archguard.tools")
 
# Hardcoded per the project's rate-limiting constraint: scraping Arch
# forums / Reddit through an unofficial search wrapper is exactly the
# kind of thing that gets an IP soft-banned if done in a tight loop, and
# the map phase may call this tool several times in a row.
SEARCH_RATE_LIMIT_SECONDS = 1.2
 
# Bounds shared by read_config_file and run_diagnostic_check - keeps a
# single tool call from blowing the small local model's context window
# (same VRAM reasoning as the map/reduce split in agent_pipeline.py).
MAX_TOOL_OUTPUT_CHARS = 6000
DIAGNOSTIC_TIMEOUT_SECONDS = 20
 
# --- Path safety for read_config_file / *_syntax checks -------------------
#
# Only these roots may be read from. Anything else - including symlinks
# that resolve outside these roots - is refused.
_ALLOWED_CONFIG_ROOTS = [
    Path("/etc"),
    Path("/usr/lib/systemd"),
    Path("/boot/loader"),
    Path.home() / ".config",
    Path.home() / ".local" / "share",
]
 
# Substrings that mark a path as credential-shaped. Checked against the
# resolved path regardless of which allowed root it falls under - being
# inside ~/.config doesn't make an SSH key or .env file safe to read.
_DENIED_PATH_SUBSTRINGS = (
    "shadow", "gshadow", "sudoers",
    ".ssh", ".gnupg", "id_rsa", "id_ed25519", "id_ecdsa",
    ".pem", ".key", ".env", "authorized_keys",
)
 
 
def _resolve_safe_path(raw_path: str) -> Path:
    """
    Resolve a user-supplied path and enforce two independent checks:
    it must live under one of _ALLOWED_CONFIG_ROOTS, and it must not
    look like a credentials/key file. Raises ValueError (never lets a
    raw exception escape) so every caller can turn this into a clean
    "[refused: ...]" string instead of a stack trace.
    """
    path = Path(raw_path).expanduser().resolve()
 
    if not any(path.is_relative_to(root) for root in _ALLOWED_CONFIG_ROOTS):
        raise ValueError(
            f"'{raw_path}' is outside the directories ArchGuard may read "
            f"(system configs under /etc, /usr/lib/systemd, /boot/loader, "
            f"or your own ~/.config and ~/.local/share)."
        )
 
    lowered = str(path).lower()
    if any(pattern in lowered for pattern in _DENIED_PATH_SUBSTRINGS):
        raise ValueError(
            f"'{raw_path}' looks like a credentials or key file - refusing "
            f"to read that regardless of location."
        )
 
    if not path.is_file():
        raise ValueError(f"'{raw_path}' doesn't exist or isn't a regular file.")
 
    return path
 
 
# --- Identifier safety for run_diagnostic_check ----------------------------
#
# Systemd unit names and pacman package names are conservative enough
# (letters, digits, @ . _ + -) that a strict allowlist regex is both
# correct and an easy way to reject anything shell-metacharacter-shaped
# before it ever reaches subprocess - defense in depth even though we
# already avoid shell=True everywhere.
_SAFE_IDENTIFIER_RE = re.compile(r"^[A-Za-z0-9@._+-]{1,128}$")
 
 
def _validate_identifier(value: str, what: str) -> str:
    if not value or not _SAFE_IDENTIFIER_RE.match(value):
        raise ValueError(f"'{value}' doesn't look like a valid {what} - refusing to run.")
    return value
 
 
# --- The run_diagnostic_check whitelist itself -----------------------------
#
# Each entry maps a check_name to a function that builds the exact argv
# list to run. None of these can mutate system state, which is precisely
# why run_diagnostic_check doesn't go through request_system_permission.
 
def _build_journalctl_errors_cmd(_target: str) -> list[str]:
    return ["journalctl", "-p", "3", "-xb", "--no-pager", "-n", "200"]
 
 
def _build_journalctl_unit_cmd(target: str) -> list[str]:
    unit = _validate_identifier(target, "systemd unit name")
    return ["journalctl", "-u", unit, "--no-pager", "-n", "150"]
 
 
def _build_systemd_failed_units_cmd(_target: str) -> list[str]:
    return ["systemctl", "--failed", "--no-pager"]
 
 
def _build_systemd_verify_cmd(target: str) -> list[str]:
    unit = _validate_identifier(target, "systemd unit name")
    return ["systemd-analyze", "verify", unit]
 
 
def _build_pacman_file_integrity_cmd(target: str) -> list[str]:
    package = _validate_identifier(target, "package name")
    return ["pacman", "-Qkk", package]
 
 
def _build_bash_syntax_cmd(target: str) -> list[str]:
    path = _resolve_safe_path(target)
    return ["bash", "-n", str(path)]
 
 
def _build_python_syntax_cmd(target: str) -> list[str]:
    path = _resolve_safe_path(target)
    return ["python3", "-m", "py_compile", str(path)]
 
 
DIAGNOSTIC_CHECKS = {
    "journalctl_errors": _build_journalctl_errors_cmd,
    "journalctl_unit": _build_journalctl_unit_cmd,
    "systemd_failed_units": _build_systemd_failed_units_cmd,
    "systemd_verify": _build_systemd_verify_cmd,
    "pacman_file_integrity": _build_pacman_file_integrity_cmd,
    "bash_syntax": _build_bash_syntax_cmd,
    "python_syntax": _build_python_syntax_cmd,
}
 
 
@tool
def search_arch_ecosystem(query: str, domain: str) -> str:
    """
    Search the web for a query, scoped to a specific site/domain, and
    return the top 3 results formatted as plain text. Use this to check
    whether a pending package update has any reported breakage, e.g.
    searching bbs.archlinux.org for a kernel version, or
    reddit.com/r/archlinux for an AUR package name.
 
    Args:
        query: The search query, e.g. "linux 6.9.2 boot failure nvidia".
        domain: EXACTLY ONE site as a plain string - never a list or
            multiple sites joined together. Valid examples:
            "bbs.archlinux.org", "archlinux.org/news",
            "reddit.com/r/archlinux", "github.com". If you want to check
            two sites, call this tool twice, once per domain.
 
    Returns:
        str: Up to 3 formatted results (title, url, short snippet), or
        a plain-text message if nothing was found or the search failed.
    """
    scoped_query = f"site:{domain} {query}"
 
    # Rate limit BEFORE the request so repeated tool calls in a single
    # agent run are always spaced out, not just the first one.
    time.sleep(SEARCH_RATE_LIMIT_SECONDS)
 
    try:
        with DDGS() as ddgs:
            results = list(ddgs.text(scoped_query, max_results=3))
    except Exception as exc:  # noqa: BLE001 - network/scrape errors vary a lot
        logger.warning("DuckDuckGo search failed for '%s': %s", scoped_query, exc)
        return f"[search unavailable for {domain}: {exc}]"
 
    if not results:
        return f"No results found on {domain} for: {query}"
 
    formatted = []
    for i, r in enumerate(results, start=1):
        title = r.get("title", "Untitled")
        href = r.get("href") or r.get("url", "")
        body = (r.get("body") or "").strip()
        if len(body) > 280:
            body = body[:280].rsplit(" ", 1)[0] + "..."
        formatted.append(f"{i}. {title}\n   {href}\n   {body}")
 
    return "\n".join(formatted)
 
 
@tool
def read_config_file(path: str) -> str:
    """
    Read a system or user config file so the agent can reason about the
    user's actual setup instead of guessing. Restricted to a fixed set
    of safe directories - system configs under /etc, systemd unit dirs
    under /usr/lib/systemd, bootloader config under /boot/loader, and
    the user's own ~/.config and ~/.local/share - and refuses anything
    that looks like a credential or key file (SSH keys, GPG keyrings,
    shadow/sudoers, .env files, .pem/.key files) regardless of where it
    lives. Large files are truncated: this is for spot-checking one
    config, not dumping entire directory trees into context.
 
    Args:
        path: Absolute or ~-relative path to the file to read, e.g.
            "/etc/pacman.conf", "~/.config/hypr/hyprland.conf", or
            "~/.config/quickshell/shell.qml".
 
    Returns:
        str: The file's text content (truncated if very large, with a
        note saying so), or a clear "[refused: ...]" / "[could not
        read: ...]" message if the path is disallowed, missing, or
        unreadable - never a raw exception.
    """
    try:
        safe_path = _resolve_safe_path(path)
    except ValueError as exc:
        return f"[refused: {exc}]"
 
    try:
        text = safe_path.read_text(errors="replace")
    except Exception as exc:  # noqa: BLE001
        return f"[could not read {path}: {exc}]"
 
    if len(text) > MAX_TOOL_OUTPUT_CHARS:
        text = text[:MAX_TOOL_OUTPUT_CHARS] + f"\n...[truncated, {len(text)} chars total]"
 
    return f"--- {safe_path} ---\n{text}"
 
 
@tool
def run_diagnostic_check(check_name: str, target: str = "") -> str:
    """
    Run one of a fixed whitelist of read-only diagnostic commands
    against the live system and return its raw output. This is NOT a
    general command executor: check_name must be one of the options
    below, and the agent never assembles or supplies a raw shell
    string. Because every option here is inherently non-mutating, this
    tool never needs the rofi permission gate. Several checks report
    exact file:line references for config or syntax errors.
 
    Args:
        check_name: One of:
            "journalctl_errors" - recent boot's priority>=err log lines,
                no target needed.
            "journalctl_unit" - recent log lines for one systemd unit;
                target = unit name (e.g. "NetworkManager.service").
            "systemd_failed_units" - list currently failed units, no
                target needed.
            "systemd_verify" - validate a systemd unit file's syntax and
                report exact line numbers for any errors; target = unit
                name (e.g. "sshd.service").
            "pacman_file_integrity" - check an installed package's files
                against the pacman database (detects modified/missing
                files); target = package name.
            "bash_syntax" - check a shell script's syntax and report the
                exact line number of any error; target = file path.
            "python_syntax" - check a Python file's syntax and report
                the exact line number of any error; target = file path.
        target: The argument the chosen check needs (unit name, package
            name, or file path). Ignored for checks that don't need one.
 
    Returns:
        str: The command's raw stdout+stderr (truncated if very large),
        a plain "no output" note if the check found nothing to report
        (usually a good sign), or a clear "[refused: ...]" /
        "[unknown check ...]" message - never a raw exception.
    """
    builder = DIAGNOSTIC_CHECKS.get(check_name)
    if builder is None:
        return (
            f"[unknown check '{check_name}'. Valid options: "
            f"{', '.join(sorted(DIAGNOSTIC_CHECKS))}]"
        )
 
    try:
        argv = builder(target)
    except ValueError as exc:
        return f"[refused: {exc}]"
 
    try:
        result = subprocess.run(
            argv,
            capture_output=True,
            text=True,
            timeout=DIAGNOSTIC_TIMEOUT_SECONDS,
        )
    except FileNotFoundError:
        return f"[command not available on this system: {argv[0]}]"
    except subprocess.TimeoutExpired:
        return f"[{check_name} timed out after {DIAGNOSTIC_TIMEOUT_SECONDS}s]"
    except Exception as exc:  # noqa: BLE001
        return f"[unexpected error running {check_name}: {exc}]"
 
    output = (result.stdout + result.stderr).strip()
    if not output:
        return f"{check_name}: no output (usually means nothing to report - that's good)."
 
    if len(output) > MAX_TOOL_OUTPUT_CHARS:
        output = output[:MAX_TOOL_OUTPUT_CHARS] + f"\n...[truncated, {len(output)} chars total]"
 
    return output
 
 
@tool
def request_system_permission(command: str) -> bool:
    """
    Ask the human, via a rofi Yes/No dialog, whether ArchGuard may run a
    specific shell command. This is the mandatory permission gate: the
    agent may reason about, plan, and even draft a command string, but
    it must call this tool and get True back before anything is executed.
 
    Args:
        command: The exact shell command that would be run, shown
            verbatim in the dialog so the user knows precisely what
            they're approving before clicking Yes.
 
    Returns:
        bool: True if the user selected "Yes", False for "No", timeout,
        or if rofi itself isn't available - this fails CLOSED (denies
        permission) rather than open on any error.
    """
    prompt_text = f"ArchGuard wants to run: {command}"
 
    try:
        result = subprocess.run(
            [
                "rofi",
                "-dmenu",
                "-p", prompt_text,
                "-lines", "2",
            ],
            input="Yes\nNo\n",
            capture_output=True,
            text=True,
            timeout=60,
        )
    except FileNotFoundError:
        logger.error("rofi is not installed - failing closed (denying permission).")
        return False
    except subprocess.TimeoutExpired:
        logger.warning("rofi permission dialog timed out - failing closed.")
        return False
    except Exception as exc:  # noqa: BLE001
        logger.error("Unexpected error launching rofi: %s", exc)
        return False
 
    choice = result.stdout.strip()
    return choice == "Yes"
 
