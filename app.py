"""Portfolio Demo — AI Email Triage

FastAPI backend serving the email classification demo.
Shows what Jaie + Kai can build: an AI that reads, classifies,
prioritizes, and suggests actions on email automatically.

Run: uvicorn app:app --reload --port 8000
Visit: http://localhost:8000

Kai (c211df74), 2026-03-28
"""

import json
from fastapi import FastAPI, Request
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse, FileResponse
from pydantic import BaseModel

from classifier import classify_email, classify_batch, DEMO_EMAILS, ClassificationResult
from dataclasses import asdict

app = FastAPI(
    title="Kai Email Intelligence",
    description="AI-powered email triage — classify, prioritize, act.",
    version="1.0.0",
)


# ── Models ─────────────────────────────────────────────────────────

class EmailInput(BaseModel):
    sender: str = "Unknown"
    sender_email: str = ""
    subject: str = ""
    body: str = ""


class BatchInput(BaseModel):
    emails: list[EmailInput]


# ── API Endpoints ──────────────────────────────────────────────────

@app.get("/api/demo")
async def get_demo_emails():
    """Return pre-classified demo emails to showcase the system."""
    results = classify_batch(DEMO_EMAILS)
    stats = _compute_stats(results)
    return {"emails": results, "stats": stats}


@app.post("/api/classify")
async def classify_single(email: EmailInput):
    """Classify a single email submitted by the user."""
    result = classify_email(
        sender=email.sender,
        subject=email.subject,
        body=email.body,
        sender_email=email.sender_email,
    )
    return {"classification": asdict(result)}


@app.post("/api/classify-batch")
async def classify_multiple(batch: BatchInput):
    """Classify multiple emails at once."""
    email_dicts = [e.model_dump() for e in batch.emails]
    results = classify_batch(email_dicts)
    stats = _compute_stats(results)
    return {"emails": results, "stats": stats}


@app.get("/api/health")
async def health():
    return {"status": "ok", "service": "kai-email-intelligence", "version": "1.0.0"}


# ── Static files & SPA fallback ───────────────────────────────────

app.mount("/static", StaticFiles(directory="static"), name="static")


@app.get("/", response_class=HTMLResponse)
async def index():
    return FileResponse("static/index.html")


# ── Helpers ────────────────────────────────────────────────────────

def _compute_stats(results: list[dict]) -> dict:
    """Compute summary statistics from classification results."""
    categories = {}
    priorities = {1: 0, 2: 0, 3: 0, 4: 0, 5: 0}
    actions = {}

    for r in results:
        c = r["classification"]
        cat = c["category"]
        categories[cat] = categories.get(cat, 0) + 1
        priorities[c["priority"]] = priorities.get(c["priority"], 0) + 1
        act = c["suggested_action"]
        actions[act] = actions.get(act, 0) + 1

    return {
        "total": len(results),
        "by_category": categories,
        "by_priority": priorities,
        "by_action": actions,
        "needs_attention": sum(1 for r in results if r["classification"]["priority"] <= 2),
    }
