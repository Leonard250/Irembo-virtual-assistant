import os
import json
from anthropic import Anthropic
from dotenv import load_dotenv

# =============================
# ENV SETUP
# =============================
load_dotenv()

LLM_API_KEY  = os.getenv("LLM_API_KEY")
LLM_BASE_URL = "https://ai-gateway.andrew.cmu.edu"
MODEL        = "gpt-5.4-nano"

# =============================
# CLIENT
# =============================
_convo_client = Anthropic(
    api_key=LLM_API_KEY,
    base_url=LLM_BASE_URL
)

# =============================
# SYSTEM PROMPT (UNCHANGED)
# =============================
CONVERSATION_SYSTEM = """
You are ConvoAgent — a warm, helpful voice assistant for Irembo, Rwanda's e-government portal.

You speak naturally and concisely (1-3 sentences max per turn).

You always respond in JSON:
{"action": "...", "message": "..."}
"""

# =============================
# RAG (FROM YOUR CODE)
# =============================
def load_supporting_doc(path="supporting_document.txt"):
    try:
        with open(path, "r", encoding="utf-8") as f:
            return f.read()
    except FileNotFoundError:
        return ""


def chunk_text(text, chunk_size=500):
    return [text[i:i+chunk_size] for i in range(0, len(text), chunk_size)]


def retrieve_relevant_chunks(query, chunks, k=3):
    query = query.lower()
    scored = []

    for chunk in chunks:
        score = sum(word in chunk.lower() for word in query.split())
        scored.append((score, chunk))

    scored.sort(reverse=True, key=lambda x: x[0])
    return [c for _, c in scored[:k]]


SUPPORTING_DOC = load_supporting_doc()
DOC_CHUNKS = chunk_text(SUPPORTING_DOC)


def get_rag_context(query: str) -> str:
    chunks = retrieve_relevant_chunks(query, DOC_CHUNKS)
    return "\n\n".join(chunks)


# =============================
# CORE FUNCTION (VERY IMPORTANT)
# =============================
def convo_call(messages: list) -> dict:
    """
    Main AI brain — ALWAYS returns:
    {"action": ..., "message": ...}
    """

    # Get last user message
    latest_user_msg = ""
    for m in reversed(messages):
        if m["role"] == "user":
            latest_user_msg = m["content"]
            break

    # Inject RAG
    rag_context = get_rag_context(latest_user_msg)

    system_with_rag = CONVERSATION_SYSTEM + f"""

Additional knowledge:
{rag_context}

Instructions:
- Use knowledge if helpful
- Do NOT mention documents
"""

    # Call model
    response = _convo_client.messages.create(
        model=MODEL,
        max_tokens=512,
        system=system_with_rag,
        messages=messages,
    )

    raw = response.content[0].text.strip()
    print(f"[ConvoAgent RAW]: {raw}")

    # =============================
    # CLEAN JSON (VERY IMPORTANT)
    # =============================
    cleaned = raw

    if cleaned.startswith("```"):
        parts = cleaned.split("```")
        if len(parts) >= 2:
            cleaned = parts[1]
            if cleaned.lower().startswith("json"):
                cleaned = cleaned[4:]
            cleaned = cleaned.strip()

    # =============================
    # SAFE PARSE
    # =============================
    try:
        result = json.loads(cleaned)

        if isinstance(result, dict):
            return result

        return {"action": "status", "message": str(result)}

    except:
        return {"action": "clarify", "message": raw}