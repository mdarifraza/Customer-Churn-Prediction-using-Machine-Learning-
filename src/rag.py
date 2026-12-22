"""Basic RAG: retrieve retention tips for a customer, optionally rewrite them with an LLM.

Retrieval uses TF-IDF (scikit-learn), so no model download and it runs on a small laptop.
"""
import os
import re
from functools import lru_cache
from dotenv import load_dotenv

load_dotenv()

import requests
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.config import ROOT, log

PLAYBOOK = ROOT / "data" / "knowledge" / "retention_playbook.md"


@lru_cache
def load_index():
    text = PLAYBOOK.read_text(encoding="utf-8")
    chunks = []
    for part in re.split(r"^## ", text, flags=re.M)[1:]:
        title, body = part.split("\n", 1)
        chunks.append({"title": title.strip(), "text": body.strip()})
    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
    matrix = vectorizer.fit_transform([c["title"] + " " + c["text"] for c in chunks])
    return chunks, vectorizer, matrix


def reasons_to_query(reasons):
    # Only reasons that push towards churn, e.g. Contract_Month-to-month -> "Contract Month to month"
    words = [re.sub(r"[_\-]", " ", r["feature"]) for r in reasons if r["impact"] > 0]
    return " ".join(words)


def profile_to_query(c):
    """Turn the customer's own fields into playbook words, so numbers like tenure can match text."""
    words = [str(c["Contract"]), str(c["InternetService"]) + " internet", str(c["PaymentMethod"]) + " payment"]
    if c["TechSupport"] == "No":
        words.append("No tech support")
    if c["OnlineSecurity"] == "No":
        words.append("No online security")
    if c["tenure"] < 12:
        words.append("Short tenure new customer")
    if c["MonthlyCharges"] > 70:
        words.append("High monthly charges")
    if c["SeniorCitizen"] == 1:
        words.append("Senior citizen")
    if "Yes" in (c["StreamingTV"], c["StreamingMovies"]):
        words.append("Streaming services")
    return " ".join(words)


def retrieve(query, k=3):
    chunks, vectorizer, matrix = load_index()
    scores = cosine_similarity(vectorizer.transform([query]), matrix)[0]
    top = scores.argsort()[::-1][:k]
    return [{**chunks[i], "score": round(float(scores[i]), 3)} for i in top if scores[i] > 0]


def ask_llm(question, prediction, tips):
    key = os.getenv("GROQ_API_KEY")
    if not key:
        return None
    context = "\n".join(f"- {t['title']}: {t['text']}" for t in tips)
    reasons = ", ".join(f"{r['feature']} ({r['impact']:+.2f})" for r in prediction["reasons"])
    prompt = (f"Churn probability: {prediction['probability']:.0%}. Model reasons: {reasons}.\n"
              f"Playbook:\n{context}\n\nQuestion: {question}\n"
              "Answer in 4 short bullet points using ONLY the playbook. "
              "Do not invent offers, prices or numbers. If the playbook does not cover it, say so.")
    try:
        r = requests.post("https://api.groq.com/openai/v1/chat/completions", timeout=30,
                          headers={"Authorization": f"Bearer {key}"},
                          json={"model": os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile"),
                                "messages": [{"role": "user", "content": prompt}], "temperature": 0.2})
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"]
    except (requests.RequestException, KeyError, ValueError) as e:
        log.warning("LLM call failed, using playbook text only: %s", e)
        return None


def advise(prediction, customer, question=""):
    query = f"{reasons_to_query(prediction['reasons'])} {profile_to_query(customer)} {question}"
    tips = retrieve(query)
    answer = ask_llm(question or "What should we do to keep this customer?", prediction, tips)
    return {"tips": tips, "llm_answer": answer}
