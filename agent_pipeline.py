
"""
agent_pipeline.py
------------------
Sequential Map-Reduce orchestration of the update-safety-check.
 
WHY MAP-REDUCE (read this before touching the flow below):
The target machine has an RTX 4060 (8GB VRAM) running qwen2.5-coder:7b
locally via Ollama. If we dumped core updates + AUR updates + flatpak
updates + a pile of web search results all into ONE giant prompt, we'd
push the model well past a comfortable context window and get slow,
degraded, or truncated reasoning back. Instead:
 
  MAP    - Run one small, narrowly-scoped agent call per package
           ecosystem (core, then AUR), each holding ONLY that
           ecosystem's update list plus a couple of scoped web
           searches in its context window.
  REDUCE - Take the short text conclusions those map calls produced
           (not the raw search results - just their summaries) and
           feed only those into a single final call that writes the
           human-readable briefing.
 
Crucially this is SEQUENTIAL, not parallel: each map call fully
completes (and its context is discarded) before the next one starts.
Running both agents concurrently would double the peak VRAM pressure
at any given moment, which is exactly what we're trying to avoid.
 
WHY ToolCallingAgent AND NOT CodeAgent:
smolagents offers two agent flavors. CodeAgent makes the model write and
execute Python snippets each step - powerful, but it requires the model
to reliably produce a strict "Thoughts: ... <code>...</code>" format on
every turn. A 7B local model under Ollama frequently breaks that
contract: it drifts into plain prose with no code block, or emits
almost-valid Python (broken comprehensions, inconsistent variable state
across steps). ToolCallingAgent instead uses classic JSON-style tool
calls, leaning on the model's native function-calling fine-tuning rather
than its code-writing ability. Our map-phase task is simple enough
(call search_arch_ecosystem a handful of times, then summarize) that we
don't need arbitrary code execution, so ToolCallingAgent trades a bit of
flexibility for a lot more reliability on a small local model - exactly
the right trade here.
"""
 
import logging
 
from smolagents import OpenAIServerModel, ToolCallingAgent
 
from tools import read_config_file, run_diagnostic_check, search_arch_ecosystem
 
logger = logging.getLogger("archguard.agent_pipeline")
 
# Ollama exposes an OpenAI-compatible route at /v1/chat/completions, so
# we can use smolagents' stock OpenAIServerModel instead of writing a
# custom Model subclass just for Ollama.
OLLAMA_BASE_URL = "http://127.0.0.1:11434/v1"
OLLAMA_MODEL_ID = "qwen2.5-coder:7b"
 
# Ollama's OpenAI-compatible endpoint doesn't check the API key, but the
# `openai` client library smolagents uses underneath still requires a
# non-empty string to be present, or it'll refuse to construct a client.
DUMMY_API_KEY = "ollama"
 
# Keyword heuristic for "impactful" packages worth actually spending a web
# search on. This is deliberately plain Python, not LLM judgment: testing
# showed a 7B local model reliably ignores "use good judgment to skip minor
# packages" once the list gets long - it looped through searching every
# single package individually (matugen-bin, pinta, pacseek, ...) and
# exhausted max_steps before ever reaching final_answer. A deterministic
# filter guarantees the agent only ever sees a short, pre-narrowed list,
# regardless of how disciplined the model tries to be on any given run.
# Extend this list as you find categories of packages you care about.
_IMPACTFUL_PACKAGE_KEYWORDS = (
    "linux", "nvidia", "mesa", "vulkan", "amdgpu", "xf86-video",
    "plasma", "kde", "gnome", "hyprland", "sway", "kwin", "wayland",
    "systemd", "grub", "mkinitcpio", "efibootmgr", "glibc", "gcc-libs",
    "pipewire", "wireplumber", "xorg-server", "pacman", "openssl",
)
 
# Hard cap regardless of how many packages match the keyword list above -
# keeps the map-phase prompt bounded even in a worst-case matching run.
MAX_PACKAGES_TO_RESEARCH = 12
 
 
def _filter_impactful_packages(package_names: list[str]) -> tuple[list[str], int]:
    """
    Deterministically narrow a (possibly huge) update list down to the
    packages worth spending a web search on, instead of asking the LLM
    to apply that judgment itself over a long list.
 
    Returns (filtered_names, skipped_count) - skipped_count is reported
    back to the user in the final briefing so "we didn't check X" is
    visible rather than silent.
    """
    matched = [
        name for name in package_names
        if any(keyword in name.lower() for keyword in _IMPACTFUL_PACKAGE_KEYWORDS)
    ]
    filtered = matched[:MAX_PACKAGES_TO_RESEARCH]
    skipped_count = len(package_names) - len(filtered)
    return filtered, skipped_count
 
 
def _build_model() -> OpenAIServerModel:
    """Build the single Model instance shared by every phase below."""
    return OpenAIServerModel(
        model_id=OLLAMA_MODEL_ID,
        api_base=OLLAMA_BASE_URL,
        api_key=DUMMY_API_KEY,
    )
 
 
def _map_phase_check(
    model: OpenAIServerModel,
    updates: list[str],
    domains: list[str],
    ecosystem_label: str,
) -> str:
    """
    One MAP call: a fresh, small ToolCallingAgent that only has the
    search tool and this ecosystem's update list in context. Returns a
    short intermediate text report - this is NOT the final user-facing
    output, just input for the reduce step.
    """
    if not updates:
        return f"No pending {ecosystem_label} updates."
 
    # Keep the prompt itself light: just package names, not full
    # "old -> new" version strings, which add tokens without adding
    # much the LLM needs to decide what's worth searching for.
    package_names = [line.split()[0] for line in updates if line.strip()]
 
    # Deterministic filtering BEFORE the LLM ever sees this list - see
    # _filter_impactful_packages' docstring for why this replaced asking
    # the model to self-filter.
    filtered_names, skipped_count = _filter_impactful_packages(package_names)
 
    if not filtered_names:
        return (
            f"{len(package_names)} {ecosystem_label} packages pending, but "
            f"none matched the impactful-package heuristic (kernel/GPU/"
            f"desktop-environment/bootloader/systemd) - treating as routine, "
            f"no web research performed."
        )
 
    package_list_str = ", ".join(filtered_names)
    skipped_note = (
        f" ({skipped_count} other pending {ecosystem_label} packages were "
        f"skipped as routine/minor and not individually checked.)"
        if skipped_count > 0 else ""
    )
 
    agent = ToolCallingAgent(
        tools=[search_arch_ecosystem],
        model=model,
        # Hard cap on steps: this is a narrow research task, not an
        # open-ended one. We don't want a runaway agent loop burning
        # through inference time on a VRAM-constrained local model.
        # (No additional_authorized_imports here - ToolCallingAgent
        # doesn't execute code at all, so there's no sandbox to expand.)
        max_steps=6,
    )
 
    primary_domain = domains[0]
    secondary_domain = domains[1] if len(domains) > 1 else domains[0]
    task = (
        f"These {ecosystem_label} packages are pending an update and have "
        f"ALREADY been pre-filtered as worth checking (kernel, GPU drivers, "
        f"desktop environment, bootloader, or systemd components): "
        f"{package_list_str}.{skipped_note}\n"
        f"For each package, call search_arch_ecosystem to check for recent "
        f"breakage or regression reports. IMPORTANT: domain must be exactly "
        f"ONE plain string per call, never a list. Call the tool with "
        f'domain="{primary_domain}" first for each package; only also try '
        f'domain="{secondary_domain}" for a package if the first search '
        f"found nothing useful. Once you've checked all the packages above, "
        f"call final_answer with a short plain-text summary: which packages "
        f"(if any) look risky, and why, citing what you found."
    )
 
    try:
        result = agent.run(task)
        return str(result)
    except Exception as exc:  # noqa: BLE001
        logger.error("Map phase failed for %s: %s", ecosystem_label, exc)
        return (
            f"[Could not complete research on {ecosystem_label} updates due "
            f"to an internal error: {exc}. Raw pending packages: "
            f"{package_list_str}]"
        )
 
 
def _reduce_phase(
    model: OpenAIServerModel,
    core_report: str,
    aur_report: str,
    flatpak_updates: list[str],
) -> str:
    """
    One REDUCE call: no tools, no agent loop, no code execution - just a
    single direct completion that synthesizes the map-phase reports
    (already short text, not raw search dumps) into one markdown
    briefing. Calling the model directly via model(messages=...) instead
    of spinning up another CodeAgent avoids paying for an unnecessary
    reasoning loop on what's fundamentally a summarization task.
    """
    flatpak_str = (
        ", ".join(line.split()[0] for line in flatpak_updates if line.strip())
        if flatpak_updates
        else "None pending."
    )
 
    synthesis_prompt = f"""You are ArchGuard, a system update safety assistant.
Write a short markdown briefing for the user summarizing whether it looks
safe to run their updates today. Base it ONLY on these three inputs:
 
## Core / official repo research
{core_report}
 
## AUR research
{aur_report}
 
## Flatpak updates (no research performed - informational only)
{flatpak_str}
 
Structure your reply as:
- A one-line verdict (looks safe / proceed with caution / hold off)
- A short bullet list of anything specifically risky, with the reason
- A one-line note on flatpak updates (informational only, no research done)
 
Be concise. Do not invent issues that weren't mentioned in the research
above - if nothing risky was found, say so plainly."""
 
    try:
        response = model(messages=[{"role": "user", "content": synthesis_prompt}])
        content = getattr(response, "content", None)
        return content if content else str(response)
    except Exception as exc:  # noqa: BLE001
        logger.error("Reduce phase failed: %s", exc)
        return (
            "ArchGuard couldn't reach the local LLM to synthesize a final "
            "briefing, but here are the raw findings:\n\n"
            f"**Core:** {core_report}\n\n**AUR:** {aur_report}\n\n"
            f"**Flatpak:** {flatpak_str}"
        )
 
 
def run_update_safety_check(system_state: dict) -> str:
    """
    Main entry point called by server.py. Takes the dict produced by
    system_context.get_system_state() and runs the full sequential
    Map-Reduce pipeline, returning one markdown string ready to send
    back to the user.
    """
    core_updates = system_state.get("core", [])
    aur_updates = system_state.get("aur", [])
    flatpak_updates = system_state.get("flatpak", [])
 
    if not core_updates and not aur_updates and not flatpak_updates:
        return "No pending updates found across pacman, AUR, or Flatpak. Nothing to check."
 
    try:
        model = _build_model()
    except Exception as exc:  # noqa: BLE001
        logger.error("Could not initialize Ollama model: %s", exc)
        return (
            "ArchGuard couldn't set up a connection to the local Ollama "
            f"instance at {OLLAMA_BASE_URL}. Is Ollama running (`ollama "
            f"serve`) and is `{OLLAMA_MODEL_ID}` pulled? "
            f"(`ollama pull {OLLAMA_MODEL_ID}`)"
        )
 
    # --- MAP PHASE (sequential, one ecosystem at a time) ---
    core_report = _map_phase_check(
        model,
        core_updates,
        domains=["archlinux.org/news", "bbs.archlinux.org"],
        ecosystem_label="core/official repo",
    )
    aur_report = _map_phase_check(
        model,
        aur_updates,
        domains=["reddit.com/r/archlinux", "github.com"],
        ecosystem_label="AUR",
    )
 
    # --- REDUCE PHASE ---
    return _reduce_phase(model, core_report, aur_report, flatpak_updates)
 
 
def run_system_diagnostics(user_query: str) -> str:
    """
    Second entry point (alongside run_update_safety_check), called by
    server.py for free-form "what's wrong with my system / why is X
    broken / check my config" style questions rather than the update
    workflow above.
 
    This is a single ToolCallingAgent with the three READ-ONLY tools:
    read_config_file, run_diagnostic_check, and search_arch_ecosystem.
    No map/reduce split here - unlike the update check, this isn't
    naturally decomposable into independent per-ecosystem chunks, and
    a single focused question rarely needs as much context as scanning
    every pending update does. All three tools are non-mutating by
    construction, so this agent never needs the rofi permission gate -
    that gate is reserved for a future tool that can actually change
    system state, which doesn't exist yet.
    """
    try:
        model = _build_model()
    except Exception as exc:  # noqa: BLE001
        logger.error("Could not initialize Ollama model: %s", exc)
        return (
            "ArchGuard couldn't set up a connection to the local Ollama "
            f"instance at {OLLAMA_BASE_URL}. Is Ollama running (`ollama "
            f"serve`) and is `{OLLAMA_MODEL_ID}` pulled? "
            f"(`ollama pull {OLLAMA_MODEL_ID}`)"
        )
 
    agent = ToolCallingAgent(
        tools=[read_config_file, run_diagnostic_check, search_arch_ecosystem],
        model=model,
        # A bit more headroom than the map phase: diagnosing something
        # concrete may reasonably take "read a config, run a check,
        # maybe search for the error message" - 3-4 tool calls plus the
        # final answer.
        max_steps=8,
    )
 
    task = (
        "You are ArchGuard's diagnostic assistant for an Arch Linux + "
        "Hyprland/Quickshell desktop. The user asked:\n\n"
        f'"{user_query}"\n\n'
        "Use read_config_file and run_diagnostic_check to gather real "
        "evidence from this specific machine before answering - don't "
        "guess or answer generically. If a diagnostic reports specific "
        "file:line locations for an error, include them exactly. If "
        "your on-system findings don't fully explain the issue, you may "
        "use search_arch_ecosystem (bbs.archlinux.org or "
        "reddit.com/r/archlinux) to check for known reports. Finish "
        "with a concise plain-text answer: what's wrong (if anything), "
        "which file/line/unit is implicated, and what the user should "
        "check or fix next. You cannot run anything that changes system "
        "state - if a real fix requires that, say so explicitly instead "
        "of pretending to have done it."
    )
 
    try:
        result = agent.run(task)
        return str(result)
    except Exception as exc:  # noqa: BLE001
        logger.error("Diagnostic agent failed: %s", exc)
        return f"ArchGuard hit an internal error while diagnosing this: {exc}"
 
