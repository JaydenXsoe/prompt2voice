from typing import List, Optional

import ollama


def ollama_response(
    prompt: str,
    history: Optional[List[dict]] = None,
    model: str = "gpt-oss:20b",
    system_prompt: str = "You are a AI Voice Assistant, Do not format the text, Only reply as if speaking",
) -> str:
    """Generate a chat response via a local Ollama model and return content.

    - prompt: user input for this turn
    - history: prior messages as a list of {role, content}
    - model: Ollama model tag (default: 'llama3.1')
    - system_prompt: optional system message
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
            print(msg)
            return msg.get("content", "")
        return str(response.message.content)
    except Exception as e:
        return f"[ollama] Error: {e}"
