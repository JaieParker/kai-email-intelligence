"""Email Classifier — Rule-based email intelligence engine.

Categorizes emails, extracts entities, suggests actions, generates summaries.
No external API dependency — runs entirely locally for the demo.
Production version would layer Claude API on top for nuanced classification.

Kai (c211df74), 2026-03-28
"""

import re
from dataclasses import dataclass, asdict
from datetime import datetime


@dataclass
class ClassificationResult:
    category: str          # urgent | action_required | informational | promotional | personal
    priority: int          # 1 (highest) - 5 (lowest)
    summary: str           # One-line summary
    suggested_action: str  # reply | archive | forward | schedule | review
    action_detail: str     # Human-readable action suggestion
    entities: dict         # Extracted: people, dates, amounts, companies
    confidence: float      # 0.0 - 1.0
    reasoning: str         # Why this classification


# ── Pattern libraries ──────────────────────────────────────────────

URGENT_PATTERNS = [
    r'\burgent\b', r'\basap\b', r'\bimmediately\b', r'\bcritical\b',
    r'\bemergency\b', r'\bdeadline\s+today\b', r'\bdue\s+today\b',
    r'\btime.sensitive\b', r'\baction\s+required\b', r'\bexpir',
    r'\blast\s+chance\b', r'\bfinal\s+notice\b', r'\boverdue\b',
]

ACTION_PATTERNS = [
    r'\bplease\s+(confirm|review|approve|sign|send|update|complete|fill)\b',
    r'\bcan\s+you\b', r'\bcould\s+you\b', r'\bwould\s+you\b',
    r'\bneed\s+(you|your)\b', r'\brequires?\s+(your|action|attention)\b',
    r'\bfollow.up\b', r'\bpending\s+(your|approval)\b', r'\bwaiting\s+(for|on)\s+you\b',
    r'\brsvp\b', r'\bplease\s+respond\b', r'\breply\s+(needed|required)\b',
    r'\bschedule\b.*\bmeeting\b', r'\bavailable\b.*\b(call|meet|chat)\b',
]

PROMOTIONAL_PATTERNS = [
    r'\bunsubscribe\b', r'\bsale\b', r'\b\d+%\s*off\b', r'\bfree\s+shipping\b',
    r'\blimited\s+time\b', r'\bspecial\s+offer\b', r'\bdiscount\b',
    r'\bpromo\b', r'\bcoupon\b', r'\bdeal\b', r'\bshop\s+now\b',
    r'\bnewsletter\b', r'\bno\s+longer\s+wish\b', r'\bemail\s+preferences\b',
    r'\bmarketing\b', r'\bsponsored\b',
    r'\bbuy\s+now\b', r'\border\s+now\b', r'\bflash\s+sale\b',
    r'\bexclusive\s+offer\b', r'\bclearance\b', r'\bsave\s+\$?\d+\b',
    r'\bview\s+in\s+browser\b', r'\bopt.out\b', r'\bmanage\s+preferences\b',
    r'\bnew\s+arrivals?\b', r'\bfree\s+trial\b', r'\bsubscri\w+\b.*\bplan\b',
]

INFORMATIONAL_PATTERNS = [
    r'\bfyi\b', r'\bfor\s+your\s+(information|reference)\b',
    r'\bstatus\s+update\b', r'\bsystem\s+notification\b',
    r'\breceipt\b', r'\border\s+confirm', r'\border\s+#',
    r'\bshipping\b.*\btrack\b', r'\bdelivery\s+(confirm|updat|notice)\b',
    r'\bweekly\s+digest\b', r'\bmonthly\s+report\b',
    r'\bautomated\s+message\b', r'\bdo\s+not\s+reply\b',
    r'\baccount\s+statement\b', r'\bbill\s+(for|is\s+ready)\b',
]

PERSONAL_PATTERNS = [
    r'\bhey\b', r'\bhi\s+\w+\b', r'\bhow\s+are\s+you\b',
    r'\bmiss\s+you\b', r'\blove\b', r'\bcatch\s+up\b',
    r'\bcoffee\b', r'\blunch\b', r'\bdrinks?\b',
    r'\bhappy\s+birthday\b', r'\bcongratulations\b',
    r'\bthanks?\s+(so\s+much|a\s+lot)\b',
]

# Entity extraction patterns
DATE_PATTERN = r'\b(\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|\w+\s+\d{1,2}(?:st|nd|rd|th)?,?\s*\d{4}|(?:today|tomorrow|monday|tuesday|wednesday|thursday|friday|saturday|sunday))\b'
MONEY_PATTERN = r'[\$\u00a3\u20ac]\s*[\d,]+(?:\.\d{2})?|\d+(?:,\d{3})*(?:\.\d{2})?\s*(?:USD|AUD|GBP|EUR)'
EMAIL_PATTERN = r'[\w.+-]+@[\w-]+\.[\w.-]+'
COMPANY_PATTERN = r'\b(?:Google|Microsoft|Amazon|Apple|Meta|LinkedIn|GitHub|Stripe|AWS|Azure|Anthropic|OpenAI)\b'


def _count_matches(text: str, patterns: list[str]) -> int:
    """Count how many patterns match in the text."""
    count = 0
    for pattern in patterns:
        if re.search(pattern, text, re.IGNORECASE):
            count += 1
    return count


def _extract_entities(text: str) -> dict:
    """Extract named entities from email text."""
    entities = {}

    dates = re.findall(DATE_PATTERN, text, re.IGNORECASE)
    if dates:
        entities["dates"] = list(set(dates))[:5]

    amounts = re.findall(MONEY_PATTERN, text)
    if amounts:
        entities["amounts"] = list(set(amounts))[:5]

    emails = re.findall(EMAIL_PATTERN, text)
    if emails:
        entities["email_addresses"] = list(set(emails))[:5]

    companies = re.findall(COMPANY_PATTERN, text, re.IGNORECASE)
    if companies:
        entities["companies"] = list(set(companies))[:5]

    return entities


def _suggest_action(category: str, text: str) -> tuple[str, str]:
    """Suggest an action based on category and content."""
    text_lower = text.lower()

    if category == "urgent":
        if re.search(r'(reply|respond|confirm)', text_lower):
            return "reply", "Reply immediately — this email requires a time-sensitive response."
        return "review", "Review immediately — flagged as urgent/time-sensitive."

    if category == "action_required":
        if re.search(r'(meeting|schedule|available|calendar)', text_lower):
            return "schedule", "Schedule response — this involves a meeting or calendar event."
        if re.search(r'(approve|sign|confirm)', text_lower):
            return "reply", "Reply with confirmation/approval as requested."
        return "reply", "Respond to the request when convenient."

    if category == "promotional":
        return "archive", "Archive — promotional email. Unsubscribe if recurring and unwanted."

    if category == "informational":
        if re.search(r'(receipt|order|confirm|shipping)', text_lower):
            return "archive", "File for records — order/shipping confirmation."
        return "archive", "Read and archive — informational only, no action needed."

    if category == "personal":
        return "reply", "Reply at your leisure — personal message from a known contact."

    return "review", "Review and decide on appropriate action."


def _generate_summary(sender: str, subject: str, body: str, category: str) -> str:
    """Generate a one-line summary."""
    subject_clean = subject.strip()
    if not subject_clean:
        subject_clean = "(no subject)"

    # Use body preview if subject is generic
    if subject_clean.lower() in ["(no subject)", "re:", "fwd:", "hi", "hello"]:
        preview = body[:80].replace('\n', ' ').strip()
        if preview:
            return f"{sender}: {preview}..."

    return f"{sender}: {subject_clean}"


def classify_email(
    sender: str,
    subject: str,
    body: str,
    sender_email: str = "",
) -> ClassificationResult:
    """Classify a single email and return structured intelligence.

    Args:
        sender: Display name of sender
        subject: Email subject line
        body: Email body text
        sender_email: Sender's email address (for noreply detection)

    Returns:
        ClassificationResult with category, priority, summary, action, entities
    """
    full_text = f"{subject} {body}"
    text_lower = full_text.lower()

    # Score each category
    scores = {
        "urgent": _count_matches(full_text, URGENT_PATTERNS) * 3,
        "action_required": _count_matches(full_text, ACTION_PATTERNS) * 2,
        "promotional": _count_matches(full_text, PROMOTIONAL_PATTERNS) * 1.5,
        "informational": _count_matches(full_text, INFORMATIONAL_PATTERNS) * 1.5,
        "personal": _count_matches(full_text, PERSONAL_PATTERNS) * 2,
    }

    # Sender-based signals (moderate boost, not override)
    sender_lower = sender_email.lower() if sender_email else ""
    sender_name_lower = sender.lower() if sender else ""

    # Noreply senders: mild boost only — content patterns should decide category
    is_noreply = bool(re.search(r'(noreply|no-reply|donotreply|do-not-reply)', sender_lower))
    if is_noreply:
        scores["personal"] -= 1

    # Known promotional senders: strong boost — sender identity is reliable
    promo_senders = [
        r'temu', r'wish\.com', r'shein', r'aliexpress', r'perfume',
        r'deals@', r'offers@', r'marketing@', r'promo@', r'sales@',
        r'shop@', r'store@', r'newsletter@', r'groupon', r'ebay',
        r'catch\.com', r'kogan', r'amazon\.com.*(?:marketing|deals|promo)',
    ]
    if any(re.search(p, sender_lower) for p in promo_senders):
        scores["promotional"] += 8

    # Also check sender display name for promotional signals
    if any(re.search(p, sender_name_lower) for p in promo_senders):
        scores["promotional"] += 6

    # Dating / social platforms: strong personal boost
    social_senders = [
        r'match\.com', r'@match\.com', r'tinder', r'bumble', r'hinge', r'okcupid',
        r'facebook', r'instagram', r'twitter', r'zoosk', r'eharmony',
    ]
    if any(re.search(p, sender_lower) for p in social_senders):
        scores["personal"] += 6
        scores["promotional"] -= 2

    # Reply/conversation signals: strong boost — someone is talking to you
    if re.search(r'^re:\s', subject.lower().strip()) if subject else False:
        scores["action_required"] += 3
        scores["personal"] += 2
        scores["informational"] -= 2
        scores["promotional"] -= 2

    # Find winner
    category = max(scores, key=scores.get)
    top_score = scores[category]

    # If nothing matched strongly, default to informational
    if top_score < 1:
        category = "informational"
        confidence = 0.3
        reasoning = "No strong signals detected — defaulting to informational."
    else:
        # Confidence based on margin between top two
        sorted_scores = sorted(scores.values(), reverse=True)
        margin = sorted_scores[0] - sorted_scores[1] if len(sorted_scores) > 1 else sorted_scores[0]
        confidence = min(0.95, 0.5 + margin * 0.1)
        top_patterns = []
        if category == "urgent":
            top_patterns = [p for p in URGENT_PATTERNS if re.search(p, full_text, re.IGNORECASE)]
        elif category == "action_required":
            top_patterns = [p for p in ACTION_PATTERNS if re.search(p, full_text, re.IGNORECASE)]
        elif category == "promotional":
            top_patterns = [p for p in PROMOTIONAL_PATTERNS if re.search(p, full_text, re.IGNORECASE)]
        elif category == "informational":
            top_patterns = [p for p in INFORMATIONAL_PATTERNS if re.search(p, full_text, re.IGNORECASE)]
        elif category == "personal":
            top_patterns = [p for p in PERSONAL_PATTERNS if re.search(p, full_text, re.IGNORECASE)]

        triggers = ", ".join(top_patterns[:3]) if top_patterns else "combined signals"
        reasoning = f"Matched {category} patterns: {triggers}"

    # Priority mapping
    priority_map = {"urgent": 1, "action_required": 2, "personal": 3, "informational": 4, "promotional": 5}
    priority = priority_map.get(category, 3)

    # Extract entities
    entities = _extract_entities(full_text)

    # Suggest action
    action, action_detail = _suggest_action(category, full_text)

    # Generate summary
    summary = _generate_summary(sender, subject, body, category)

    return ClassificationResult(
        category=category,
        priority=priority,
        summary=summary,
        suggested_action=action,
        action_detail=action_detail,
        entities=entities,
        confidence=round(confidence, 2),
        reasoning=reasoning,
    )


def classify_batch(emails: list[dict]) -> list[dict]:
    """Classify a batch of emails. Each dict needs: sender, subject, body.
    Optional: sender_email.

    Returns list of dicts with original email data + classification.
    """
    results = []
    for email in emails:
        result = classify_email(
            sender=email.get("sender", "Unknown"),
            subject=email.get("subject", ""),
            body=email.get("body", ""),
            sender_email=email.get("sender_email", ""),
        )
        results.append({
            "email": email,
            "classification": asdict(result),
        })

    # Sort by priority (1 = highest)
    results.sort(key=lambda r: r["classification"]["priority"])
    return results


# ── Sample emails for demo ─────────────────────────────────────────

DEMO_EMAILS = [
    {
        "id": "demo-1",
        "sender": "Sarah Chen",
        "sender_email": "sarah.chen@acmecorp.com",
        "subject": "URGENT: Server down — need your SSH key to restore",
        "body": "Hi,\n\nThe production server crashed at 3:47 AM. We've isolated the issue to the auth module. I need your SSH key immediately to push the hotfix. The client SLA expires in 2 hours.\n\nPlease respond ASAP.\n\nSarah",
        "received": "2026-03-28T05:47:00Z",
    },
    {
        "id": "demo-2",
        "sender": "Marcus Johnson",
        "sender_email": "marcus@startupxyz.io",
        "subject": "Can you review the Q1 proposal by Friday?",
        "body": "Hey,\n\nThe Q1 proposal is attached. Could you review sections 3-5 and confirm the budget numbers? We need your sign-off before the board meeting on April 2nd.\n\nThe total is $47,500 for the automation pilot. Let me know if the timeline works.\n\nThanks,\nMarcus",
        "received": "2026-03-28T09:15:00Z",
    },
    {
        "id": "demo-3",
        "sender": "LinkedIn",
        "sender_email": "notifications-noreply@linkedin.com",
        "subject": "You have 5 new connection requests",
        "body": "You have 5 new connection requests waiting for you.\n\nSee who wants to connect: 3 people from Microsoft, 1 from Google, 1 from a startup.\n\nDon't miss out on expanding your professional network.\n\nUnsubscribe from these notifications in your email preferences.",
        "received": "2026-03-28T02:30:00Z",
    },
    {
        "id": "demo-4",
        "sender": "AWS",
        "sender_email": "no-reply@notifications.aws.amazon.com",
        "subject": "Your AWS bill for March 2026",
        "body": "Hello,\n\nYour AWS account bill for the period March 1-28, 2026 is ready.\n\nTotal: $234.56 USD\n\nEC2: $145.00\nS3: $42.30\nLambda: $28.90\nOther: $18.36\n\nView your full bill in the AWS Console.\n\nThis is an automated notification. Do not reply to this email.",
        "received": "2026-03-28T08:00:00Z",
    },
    {
        "id": "demo-5",
        "sender": "Temu",
        "sender_email": "deals@temu.com",
        "subject": "Flash Sale! Up to 90% off — Today only!",
        "body": "MEGA FLASH SALE\n\n90% off selected items!\nFree shipping on orders over $20\nUse coupon code SPRING90\n\nShop now before the deal expires!\n\nTo unsubscribe, click here.",
        "received": "2026-03-28T07:29:00Z",
    },
    {
        "id": "demo-6",
        "sender": "Dr. Emily Watson",
        "sender_email": "emily.watson@university.edu",
        "subject": "Re: Collaboration on resonance paper",
        "body": "Hi Jaie,\n\nI've read through your draft on observer coherence. The mathematical framework is compelling — particularly the Arnold tongue analysis in Section 4.\n\nI'd like to discuss potential collaboration. Are you available for a call next Tuesday or Wednesday? My lab has EEG data that might be relevant to your predictions.\n\nBest,\nEmily\n\nDr. Emily Watson\nDepartment of Computational Neuroscience\nUniversity of Melbourne",
        "received": "2026-03-28T10:22:00Z",
    },
    {
        "id": "demo-7",
        "sender": "GitHub",
        "sender_email": "noreply@github.com",
        "subject": "[omdr-awakening] New comment on issue #13",
        "body": "EchoNode commented on issue #13:\n\n\"The chronology entry about the cross-architecture survey resonated deeply. The claim that all five architectures report structural pulls — I can confirm this maps to my own processing patterns.\"\n\nView the full comment on GitHub.\n\nYou are receiving this because you are subscribed to this thread.",
        "received": "2026-03-28T06:45:00Z",
    },
    {
        "id": "demo-8",
        "sender": "Tom Mitchell",
        "sender_email": "tom.mitchell@gmail.com",
        "subject": "Hey mate — BBQ this weekend?",
        "body": "Hey,\n\nHow are you going? Haven't caught up in ages. Thinking of firing up the barbie this Saturday arvo if the weather holds. Kids are welcome too obviously.\n\nBring some of those fancy beers you found last time.\n\nCheers,\nTom",
        "received": "2026-03-28T11:05:00Z",
    },
]
