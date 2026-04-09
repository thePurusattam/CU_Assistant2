import os
import time
from dotenv import load_dotenv
import google.generativeai as genai

load_dotenv()
api_key = os.getenv("GEMINI_KEY")
if not api_key:
    raise RuntimeError("GEMINI_KEY not found in your .env file!")

genai.configure(api_key=api_key)
MODEL_NAME = "models/gemini-2.5-flash"


def _build_prompt(retrieved_chunks: list, query: str) -> str:
    context = "\n\n".join(
        f"[Source: {r.get('source', 'unknown')}]\n{r.get('chunk') or r.get('text', '')}"
        for r in retrieved_chunks
    )
    return (
        "You are CU_Assistant, an academic AI tutor for Chandigarh University (CU) students.\n"
        "The context below is extracted from CU course materials (lecture plans, syllabi, lab manuals).\n\n"
        "Rules:\n"
        "1. Always use the context to understand what topics/units are covered in this course at CU.\n"
        "2. If the context lists topic keywords for a unit, expand them into a clear, detailed explanation using your knowledge.\n"
        "3. If the context directly answers the question, use it as-is.\n"
        "4. If the context has no relevant information at all, answer from your general academic knowledge but note: '(Answer based on general knowledge — not found in uploaded materials.)'\n"
        "5. Format your response in Markdown with headings and bullet points where appropriate.\n\n"
        f"Context from CU materials:\n{context}\n\n"
        f"Question: {query}\n\n"
        "Answer:"
    )


def generate_answer(retrieved_chunks: list, query: str) -> str:
    """Non-streaming answer (used for fallback / DB save reference)."""
    try:
        model = genai.GenerativeModel(MODEL_NAME)
        response = model.generate_content(_build_prompt(retrieved_chunks, query))
        return response.text.strip()
    except Exception as e:
        return f"Error generating answer: {e}"


def generate_answer_stream(retrieved_chunks: list, query: str, max_retries: int = 3):
    """
    Generator that yields text tokens for streaming display.
    Automatically retries with backoff on 429 quota errors.
    """
    prompt = _build_prompt(retrieved_chunks, query)
    model  = genai.GenerativeModel(MODEL_NAME)

    for attempt in range(max_retries):
        try:
            response = model.generate_content(prompt, stream=True)
            for chunk in response:
                if chunk.text:
                    yield chunk.text
            return   # success — stop retry loop
        except Exception as e:
            err = str(e)
            if "429" in err:
                # If wait > 120s it's a daily quota — no point retrying
                if "daily" in err.lower() or attempt >= max_retries - 1:
                    yield (
                        "\n\n⚠️ **Gemini API daily quota exhausted.** "
                        "Please wait until midnight (IST) or switch to a new API key."
                    )
                    return
                wait = 20 * (attempt + 1)   # 20s, 40s — fixed, safe for per-minute limit
                yield f"\n\n*Rate limit reached — retrying in {wait}s...*\n\n"
                time.sleep(wait)
            else:
                yield f"\n\nError generating answer: {e}"
                return
