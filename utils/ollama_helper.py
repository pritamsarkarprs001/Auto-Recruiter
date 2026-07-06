"""
utils/ollama_helper.py
=======================
Beginner note:
This file is the ONLY place in the whole project that talks directly
to Ollama (our local AI model runner). Every other module (parser.py,
matcher.py, etc.) will call the functions defined here instead of
calling Ollama directly.

Why do this?
- If Ollama's API ever changes, or you switch to a different local
  LLM tool, you only need to fix this ONE file.
- It also lets us add error handling, retries, and JSON-cleanup logic
  in a single, well-tested place.

What is Ollama?
- Ollama is a free program that runs AI language models (like Llama 3)
  directly on YOUR computer — no internet or API key required after
  the model is downloaded once.
- Think of it like a local "ChatGPT engine" your code can call.
"""

import json
import sys
from pathlib import Path

import ollama
from loguru import logger

# Beginner note: when you run "python utils/ollama_helper.py" directly,
# Python only looks inside the "utils" folder for imports — it doesn't
# know about config.py sitting one level up in the project root.
# This line explicitly adds the project root to Python's search path,
# so "import config" works whether this file is run directly or
# imported from elsewhere (like app.py).
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config


def check_ollama_connection() -> bool:
    """
    Checks whether Ollama is installed, running, and reachable.

    Beginner note: We call this early in the app so we can show a
    friendly error message instead of a scary crash if Ollama isn't
    running yet.

    Returns:
        True if Ollama responds successfully, False otherwise.
    """
    try:
        client = ollama.Client(host=config.OLLAMA_HOST)
        client.list()  # Asks Ollama "what models do you have?"
        return True
    except Exception as e:
        logger.error(f"Could not connect to Ollama: {e}")
        return False


def list_available_models() -> list:
    """
    Returns a list of model names currently downloaded in Ollama.
    Useful for showing a dropdown in the Streamlit UI later.
    """
    try:
        client = ollama.Client(host=config.OLLAMA_HOST)
        response = client.list()
        return [m["model"] for m in response.get("models", [])]
    except Exception as e:
        logger.error(f"Failed to list Ollama models: {e}")
        return []


def generate_text(prompt: str, system_prompt: str = "", model: str = None,
                   temperature: float = 0.2, max_tokens: int = 800) -> str:
    """
    Sends a prompt to the local LLM and returns its plain text answer.

    Args:
        prompt: The main question/instruction for the model.
        system_prompt: Optional "role" instructions, e.g.
                       "You are an expert recruiter."
        model: Which Ollama model to use. Defaults to config setting.
        temperature: Creativity level (0.0 = very consistent/factual,
                     1.0 = more creative/random). We use LOW temperature
                     (0.2) by default because resume parsing should be
                     precise, not creative.
        max_tokens: Maximum length of the model's response, in tokens
                     (roughly 0.75 words each). Beginner note: some
                     resumes have very long skills/experience sections,
                     which need more room to fully generate as JSON than
                     a short scoring explanation does. Callers producing
                     large structured output (like parser.py) should
                     pass a higher value here than callers producing a
                     short answer (like a 2-3 sentence score explanation).

    Returns:
        The model's text response as a string.
        Returns an empty string "" if something goes wrong (caller
        should check for this).
    """
    model = model or config.OLLAMA_TEXT_MODEL

    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": prompt})

    try:
        client = ollama.Client(host=config.OLLAMA_HOST)
        response = client.chat(
            model=model,
            messages=messages,
            options={
                "temperature": temperature,
                # Beginner note: num_ctx controls how much text the model
                # can "see" AND generate combined (its context window).
                "num_ctx": config.OLLAMA_NUM_CTX,
                # num_predict caps how many tokens the model is allowed to
                # generate in its response. Without this cap, small models
                # can occasionally ramble on a long tangent in the
                # "explanation" field and never actually reach the closing
                # "}" of the JSON we asked for. But too LOW a cap causes a
                # different problem: a genuinely long, valid answer (e.g.
                # a resume with a huge skills section) gets cut off before
                # it can finish. max_tokens lets each caller pick a budget
                # appropriate to how much output it actually expects.
                "num_predict": max_tokens,
            },
        )
        return response["message"]["content"]
    except Exception as e:
        logger.error(f"Ollama generate_text failed (model={model}): {e}")
        return ""


def generate_json(prompt: str, system_prompt: str = "", model: str = None,
                   temperature: float = 0.1, max_tokens: int = 800) -> dict:
    """
    Same as generate_text(), but specifically asks the model to reply
    with JSON, and safely parses that JSON into a Python dictionary.

    This is CRITICAL for resume parsing: we want structured data
    (name, email, skills...) not a paragraph of prose.

    Beginner note: LLMs sometimes wrap JSON in markdown code fences
    like ```json ... ``` or add extra commentary. This function cleans
    that up automatically so the rest of the app doesn't break.

    Args:
        max_tokens: See generate_text() above. Pass a higher value here
            when you expect a large JSON object back (e.g. a resume with
            many skills/experience entries) — the default of 800 is
            tuned for shorter responses like a scoring explanation.

    Returns:
        A Python dict. Returns an empty dict {} if parsing fails,
        so calling code should always check `if not result:`.
    """
    model = model or config.OLLAMA_TEXT_MODEL

    # We reinforce the JSON requirement strongly, since local models
    # (especially smaller ones) sometimes forget instructions.
    json_instruction = (
        "\n\nIMPORTANT: Respond with ONLY valid JSON. "
        "No explanations, no markdown formatting, no ```json fences. "
        "Just the raw JSON object starting with { and ending with }."
    )

    full_prompt = prompt + json_instruction
    raw_response = generate_text(
        prompt=full_prompt,
        system_prompt=system_prompt,
        model=model,
        temperature=temperature,
        max_tokens=max_tokens,
    )

    if not raw_response:
        return {}

    return _safe_parse_json(raw_response)

def _safe_parse_json(text: str) -> dict:
    """
    Internal helper: tries hard to extract valid JSON from messy LLM output.

    Beginner note: this is a "defensive programming" technique — we
    assume the input might be imperfect and try multiple strategies
    before giving up.
    """
    text = text.strip()

    # Strategy 1: Remove markdown code fences if present (```json ... ```)
    if text.startswith("```"):
        text = text.strip("`")
        # Remove a leading "json" language tag if present
        if text.lower().startswith("json"):
            text = text[4:].strip()

    # Strategy 2: Try direct parsing first (fastest path, works most of the time)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # Strategy 3: Extract just the { ... } substring in case the model
    # added extra commentary before/after the JSON object.
    try:
        start = text.index("{")
        end = text.rindex("}") + 1
        json_substring = text[start:end]
        return json.loads(json_substring)
    except (ValueError, json.JSONDecodeError):
        pass

    # Strategy 4: Attempt to REPAIR a genuinely truncated response, e.g.
    # the model started a valid JSON object but got cut off mid-sentence
    # before ever writing a closing "}". This can happen if a small
    # model rambles in a text field (like "explanation") longer than
    # expected. We try progressively trimming trailing incomplete
    # content and closing any open braces/quotes, which recovers the
    # response in many common truncation cases.
    try:
        start = text.index("{")
        truncated = text[start:]
        # Cut back to the last complete key-value pair (ends in , or a
        # value), then close off any unterminated string and braces.
        repaired = truncated.rstrip()
        # If it ends mid-string (odd number of unescaped quotes), close the string.
        if repaired.count('"') % 2 != 0:
            repaired += '"'
        # Trim any trailing dangling comma before we close the object.
        repaired = repaired.rstrip(", \n\t")
        # Close any remaining open braces.
        open_braces = repaired.count("{") - repaired.count("}")
        repaired += "}" * max(open_braces, 0)
        return json.loads(repaired)
    except (ValueError, json.JSONDecodeError) as e:
        logger.warning(
            f"Failed to parse JSON from LLM response even after repair attempt: {e}\n"
            f"Raw text: {text[:300]}"
        )
        return {}


def generate_vision_response(prompt: str, image_path: str, model: str = None) -> str:
    """
    Sends an IMAGE + a text prompt to a multimodal model (like LLaVA)
    running locally in Ollama. Used for the optional "visual resume
    analysis" feature (e.g. reading a resume that's a photo/scan where
    layout matters, or a scanned handwritten note).

    Args:
        prompt: What to ask about the image.
        image_path: Local file path to the image (jpg/png).
        model: Defaults to config.OLLAMA_VISION_MODEL (e.g. "llava:7b").

    Returns:
        The model's text description/answer, or "" on failure.

    Beginner note: You must run `ollama pull llava:7b` once before
    this will work (see README Section 1 setup instructions).
    Also note: on machines with 8GB RAM or less, llava:7b may run
    very slowly or fail to load alongside everything else — consider
    this an optional feature to try only if you have 16GB+ RAM.
    """
    model = model or config.OLLAMA_VISION_MODEL

    try:
        client = ollama.Client(host=config.OLLAMA_HOST)
        response = client.chat(
            model=model,
            messages=[
                {
                    "role": "user",
                    "content": prompt,
                    "images": [image_path],
                }
            ],
            options={"num_ctx": config.OLLAMA_NUM_CTX},
        )
        return response["message"]["content"]
    except Exception as e:
        logger.error(f"Ollama vision request failed (model={model}): {e}")
        return ""


# ------------------------------------------------------------------
# Quick manual test — run this file directly to sanity-check Ollama:
#     python utils/ollama_helper.py
# ------------------------------------------------------------------
if __name__ == "__main__":
    import time

    print("Checking Ollama connection...")
    if check_ollama_connection():
        print("✅ Ollama is running!")
        print("Available models:", list_available_models())
        print(f"Using model: {config.OLLAMA_TEXT_MODEL} (num_ctx={config.OLLAMA_NUM_CTX})")
        print("\nTesting a simple generation (timing this)...")
        start = time.time()
        result = generate_text("Say hello in 5 words.")
        elapsed = time.time() - start
        print(f"Response: {result}")
        print(f"Took {elapsed:.1f} seconds")
    else:
        print("❌ Could not connect to Ollama.")
        print("Make sure you've installed Ollama and run: ollama serve")