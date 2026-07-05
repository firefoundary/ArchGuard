"""
tools.py
--------
smolagents-compatible @tool functions used by the agent pipeline:

1. search_arch_ecosystem      - scoped web search against Arch-relevant
                                 domains (bbs.archlinux.org,
                                 archlinux.org/news, reddit.com/r/archlinux,
                                 github.com, etc.)
2. request_system_permission  - the safety gate. This is the ONLY
                                 sanctioned path from "the AI decided to
                                 run something" to a human actually
                                 approving it. Nothing in this codebase
                                 should call subprocess to run a
                                 system-mutating command without going
                                 through this gate first.
"""

import logging
import subprocess
import time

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
        domain: The domain to restrict results to, e.g.
            "bbs.archlinux.org", "archlinux.org/news",
            "reddit.com/r/archlinux", or "github.com".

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
