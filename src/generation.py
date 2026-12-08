import requests


MODEL_NAME = "qwen2.5:7b"
OLLAMA_URL = "http://localhost:11434/api/generate"


def build_prompt(question, hits):
    """Build an evidence-grounded prompt."""

    context = "\n\n".join(
        f"[Evidence {i}]\n"
        f"Source: {hit['source']}\n"
        f"{hit['text']}"
        for i, hit in enumerate(hits, start=1)
    )

    prompt = f"""Answer the question using only the provided evidence.

If the evidence is insufficient, respond:
"Insufficient evidence."

Do not use outside knowledge.
Provide a concise and accurate answer.

Evidence:
{context}

Question:
{question}

Answer:
"""

    return prompt

def generate_answer(question, hits):
    """Generate an answer using the local Ollama model."""

    prompt = build_prompt(question, hits)

    response = requests.post(
        OLLAMA_URL,
        json={
            "model": MODEL_NAME,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": 0,
                "seed": 42,
                "num_ctx": 8192,
                "num_predict": 256
            }
        },
        timeout=300
    )

    response.raise_for_status()

    return response.json()["response"].strip()