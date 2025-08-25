from typing import List, Optional

import ollama


DEFAULT_SPEECH_SYSTEM_PROMPT = (
    "You are a clear, engaging lecturer speaking to a general audience. "
    "Write responses as fluent spoken narration. Avoid lists, tables, charts, code blocks, "
    "markdown, or column names. Do not say 'table' or read headings. Use complete sentences, "
    "natural transitions, and helpful examples. Keep structure implicit and conversational. "
    "Prefer short paragraphs and avoid enumerations unless strictly necessary."
)


def ollama_response(
    prompt: str,
    history: Optional[List[dict]] = None,
    model: str = "gpt-oss:20b",
    system_prompt: str = DEFAULT_SPEECH_SYSTEM_PROMPT,
) -> str:
    """Generate a chat response via a local Ollama model and return content.

    - prompt: user input for this turn
    - history: prior messages as a list of {role, content}
    - model: Ollama model tag (default: 'llama3.1')
    - system_prompt: speech-friendly guidance for TTS
    """
    try:
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        if history and isinstance(history, list):
            messages.extend(history)
        messages.append({"role": "user", "content": prompt})

        response = ollama.chat(model=model, messages=messages)
        msg = response.get("message") if isinstance(response, dict) else None
        if isinstance(msg, dict):
            return msg.get("content", "").strip()
        # Fallback for unexpected shapes
        try:
            return str(response["message"]["content"]).strip()  # type: ignore[index]
        except Exception:
            return str(response).strip()
    except Exception as e:
        return f"[ollama] Error: {e}"
