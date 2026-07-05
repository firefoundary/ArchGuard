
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
 
from tools import search_arch_ecosystem
 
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
    package_list_str = ", ".join(package_names)
 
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
 
    domain_hint = " or ".join(domains)
    task = (
        f"The following {ecosystem_label} packages are pending an update: "
        f"{package_list_str}.\n"
        f"Use the search_arch_ecosystem tool (searching {domain_hint}) to "
        f"check whether any of these specific packages have recent reports "
        f"of breakage, regressions, or required manual intervention. Only "
        f"search for packages that sound likely to be impactful (kernel, "
        f"GPU drivers, desktop environment, bootloader, systemd) - don't "
        f"search every single package if there are many minor ones. "
        f"Finish with a short plain-text summary: which packages (if any) "
        f"look risky, and why, citing what you found."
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
 
