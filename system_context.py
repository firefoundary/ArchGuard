"""
system_context.py
------------------
Gathers the current "system state" of pending package updates across
Arch Linux's three common package ecosystems: official repos (core),
the AUR, and Flatpak.

Every getter here is defensive on purpose: if a binary is missing
(e.g. no `yay` installed), there simply are no updates, or the command
errors out for any reason, we return an empty list rather than raising.
Nothing downstream (the agent pipeline, the server) should ever crash
just because one package manager isn't present on this machine.
"""

import logging
import subprocess

logger = logging.getLogger("archguard.system_context")


def _run(cmd: list[str], timeout: int = 30) -> str:
    """
    Run a command and return its stdout, or '' on any failure.

    Deliberately swallows errors here (not partially - completely) so
    that callers never need their own try/except around this: a missing
    binary, a timeout, and "command ran but had nothing to report" all
    collapse to the same "no updates in this domain" outcome.
    """
    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        # NOTE: we intentionally do not gate on result.returncode == 0.
        # `checkupdates` (pacman-contrib) exits with status 2 when there
        # are simply no pending updates - that's not an error condition,
        # it's the normal "nothing to do" case, so we just look at stdout.
        return result.stdout.strip()
    except FileNotFoundError:
        logger.info("Command not found: %s (skipping this package manager)", cmd[0])
        return ""
    except subprocess.TimeoutExpired:
        logger.warning("Command timed out: %s", " ".join(cmd))
        return ""
    except Exception as exc:  # noqa: BLE001 - blanket safety net by design
        logger.warning("Unexpected error running %s: %s", cmd, exc)
        return ""


def get_core_updates() -> list[str]:
    """
    Official repo updates via the 'checkupdates' helper (pacman-contrib).
    Requires a synced checkupdates DB (usually refreshed via a cron/timer);
    we don't force a sync here since that's a system policy decision, not
    something a middleware daemon should silently do on someone's behalf.

    Each line looks like: 'linux 6.9.1.arch1-1 -> 6.9.2.arch1-1'
    """
    output = _run(["checkupdates"])
    if not output:
        return []
    return [line.strip() for line in output.splitlines() if line.strip()]


def get_aur_updates() -> list[str]:
    """
    AUR updates via 'yay -Qua' (query-upgradeable, AUR-only, no sync).
    Each line looks like: 'some-aur-pkg 1.2.0-1 -> 1.3.0-1'
    """
    output = _run(["yay", "-Qua"])
    if not output:
        return []
    return [line.strip() for line in output.splitlines() if line.strip()]


def get_flatpak_updates() -> list[str]:
    """
    Flatpak updates via a dry run, so nothing is actually installed just
    by asking what's pending.
    """
    output = _run(["flatpak", "update", "--dry-run"])
    if not output:
        return []
    return [line.strip() for line in output.splitlines() if line.strip()]


def get_system_state() -> dict:
    """
    Single entry point used by the rest of ArchGuard. Returns a dict keyed
    by ecosystem rather than one flat list - this matters downstream:
    agent_pipeline.py relies on this separation to reason about each
    package manager in its own small, bounded LLM call instead of dumping
    every pending update into one giant prompt (see the Map-Reduce notes
    in agent_pipeline.py for why that matters on an 8GB VRAM card).
    """
    return {
        "core": get_core_updates(),
        "aur": get_aur_updates(),
        "flatpak": get_flatpak_updates(),
    }


if __name__ == "__main__":
    # Quick manual sanity check: `python system_context.py`
    import json

    print(json.dumps(get_system_state(), indent=2))
