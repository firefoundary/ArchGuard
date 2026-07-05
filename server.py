"""
server.py
---------
FastAPI daemon that mimics the OpenAI /v1/chat/completions endpoint so
the AGS sidebar can talk to it exactly like it would talk to any other
OpenAI-compatible backend - no custom protocol needed on the frontend.
 
Routing logic:
  - If the user's latest message looks update-related ("update",
    "upgrade", "what's new", etc.) -> run the full Sequential
    Map-Reduce agent pipeline over the current system state.
  - Otherwise -> pass the prompt straight through to the local Ollama
    model for a normal chat reply. No agent, no tools, no rofi prompt -
    a plain question shouldn't pay the cost (or risk) of the agent loop.
"""
 
import logging
import time
import uuid
 
import requests
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
 
from agent_pipeline import (
    OLLAMA_BASE_URL,
    OLLAMA_MODEL_ID,
    run_system_diagnostics,
    run_update_safety_check,
)
from system_context import get_system_state
 
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("archguard.server")
 
app = FastAPI(title="ArchGuard")
 
UPDATE_KEYWORDS = ("update", "upgrade", "what's new", "whats new", "upgrading")
 
# Checked before UPDATE_KEYWORDS below: a message like "will updating break
# my config" contains "update" too, but "break"/"config" signals the user
# wants the diagnostic tools (read_config_file, run_diagnostic_check), not
# the pending-updates web-search workflow.
DIAGNOSTIC_KEYWORDS = (
    "diagnose", "diagnostic", "debug", "broken", "not working", "isn't working",
    "why is", "why does", "why won't", "error", "failing", "failed", "crash",
    "check my config", "check my setup", "what's wrong",
)
 
# Plain chat goes straight to Ollama's native /api/chat (not through
# smolagents) - there's no tool use or multi-step reasoning needed for
# "what's the capital of France"-style questions, so we skip the agent
# framework entirely for that path.
OLLAMA_NATIVE_CHAT_URL = "http://127.0.0.1:11434/api/chat"
 
 
def _extract_latest_user_prompt(body: dict) -> str:
    """Pull the last 'user' message's content out of an OpenAI-style request body."""
    messages = body.get("messages", [])
    for msg in reversed(messages):
        if msg.get("role") == "user":
            return msg.get("content", "") or ""
    return ""
 
 
def _wrap_openai_response(content: str, model_name: str = OLLAMA_MODEL_ID) -> dict:
    """Wrap plain text in an OpenAI-compliant chat.completion response shape."""
    return {
        "id": f"chatcmpl-{uuid.uuid4().hex}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model_name,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop",
            }
        ],
    }
 
 
def _plain_chat_response(prompt: str) -> str:
    """
    Handle a non-update query by calling Ollama directly. Any failure
    here (Ollama down, network hiccup, timeout) is converted into a
    clean, user-facing string - never an unhandled exception that would
    surface as a 500 to the AGS frontend.
    """
    try:
        resp = requests.post(
            OLLAMA_NATIVE_CHAT_URL,
            json={
                "model": OLLAMA_MODEL_ID,
                "messages": [{"role": "user", "content": prompt}],
                "stream": False,
            },
            timeout=60,
        )
        resp.raise_for_status()
        data = resp.json()
        return data.get("message", {}).get("content", "(empty response from model)")
    except requests.exceptions.ConnectionError:
        return (
            "ArchGuard couldn't reach Ollama - is it running? Expected it "
            f"at {OLLAMA_BASE_URL}."
        )
    except requests.exceptions.Timeout:
        return "The local model took too long to respond. Please try again."
    except Exception as exc:  # noqa: BLE001 - last-resort safety net
        logger.error("Unexpected error calling Ollama directly: %s", exc)
        return f"ArchGuard hit an unexpected error talking to the local model: {exc}"
 
 
@app.post("/v1/chat/completions")
async def chat_completions(request: Request):
    try:
        body = await request.json()
    except Exception:
        return JSONResponse(
            status_code=400,
            content={"error": "Request body must be valid JSON."},
        )
 
    prompt = _extract_latest_user_prompt(body)
    if not prompt:
        return JSONResponse(
            content=_wrap_openai_response("I didn't receive a user message to respond to.")
        )
 
    is_diagnostic_query = any(kw in prompt.lower() for kw in DIAGNOSTIC_KEYWORDS)
    is_update_query = any(kw in prompt.lower() for kw in UPDATE_KEYWORDS)
 
    if is_diagnostic_query:
        try:
            reply = run_system_diagnostics(prompt)
        except Exception as exc:  # noqa: BLE001 - never let this crash the daemon
            logger.error("Diagnostic pipeline crashed: %s", exc)
            reply = (
                "ArchGuard hit an internal error while diagnosing that: "
                f"{exc}. Your system was not modified."
            )
    elif is_update_query:
        try:
            system_state = get_system_state()
            reply = run_update_safety_check(system_state)
        except Exception as exc:  # noqa: BLE001 - never let this crash the daemon
            logger.error("Update pipeline crashed: %s", exc)
            reply = (
                "ArchGuard hit an internal error while checking your "
                f"updates: {exc}. Your system was not modified."
            )
    else:
        reply = _plain_chat_response(prompt)
 
    return JSONResponse(content=_wrap_openai_response(reply))
 
 
@app.get("/health")
async def health():
    """Simple liveness check - not part of the OpenAI spec, just convenient for testing."""
    return {"status": "ok"}
 
 
if __name__ == "__main__":
    import uvicorn
 
    uvicorn.run("server:app", host="127.0.0.1", port=8008, reload=False)
