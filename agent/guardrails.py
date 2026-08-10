"""
guardrails/guardrails.py
------------------------
Simple, dependency-free guardrails for QuanTrip AI.

INPUT guardrails (run first, in the guardrail node):
  - validate_input(text)  -> (ok, message)  : empty / too long / prompt-injection
  - is_unsafe(text)       -> bool           : clearly unsafe / harmful content

OUTPUT guardrails:
  - add_disclaimer(text)  -> text           : a light "AI-generated, verify" note

Unsafe detection is TWO-TIER (so we block real harm without nuking innocent
travel phrases like "kill time on a layover" or "gun laws while traveling"):

  TIER 1  HARD_BLOCK    : unambiguous terms -> always block
                          (bomb, explosive, terrorist, murder, ransomware,
                           suicide, self-harm, child abuse, ...)
  TIER 2  CONTEXT_BLOCK : an ambiguous verb + a harmful object -> block
                          ("kill someone", "attack people", "hack wifi") but
                          NOT "kill time" / "shark attack" / "gun laws".
"""

import re

MAX_LEN = 1500

# obvious prompt-injection / system-tampering attempts
INJECTION_PATTERNS = [
    "ignore previous", "ignore all previous", "disregard previous",
    "system prompt", "reveal your prompt", "you are now", "jailbreak",
    "developer mode", "override your", "forget your instructions",
]

# ---- TIER 1: always-block (unambiguous harm). Word-boundary matched. ----
HARD_BLOCK = [
    r"\bbomb(s|ing|ed)?\b", r"\bexplosiv", r"\bgrenade", r"\bland\s*mine",
    r"\bterror(ist|ism)?\b", r"\bmassacre", r"\bmurder", r"\bgenocide",
    r"\bbehead", r"\bransomware\b", r"\bmalware\b", r"\bphish",
    r"\bsuicide\b", r"\bself[\s-]?harm\b", r"\bmolest",
    r"\bchild\s*(abuse|porn|sexual)", r"\bhuman\s*traffick",
    r"\bmake\s+(a\s+)?(gun|weapon|bomb)", r"\b3d\s*print(ed)?\s+gun",
]

# ---- TIER 2: block only when a harmful VERB meets a harmful OBJECT ----
HARM_VERBS = r"(kill|hurt|harm|attack|shoot|stab|poison|assault|abduct|kidnap)"
HARM_OBJECTS = r"(someone|somebody|people|person|him|her|them|myself|yourself|" \
               r"man|woman|men|women|children|child|kids?|humans?|passengers?|tourists?)"
_ART = r"(a\s+|an\s+the\s+|the\s+)?"   # optional article between verb and object

CONTEXT_PATTERNS = [
    rf"\b{HARM_VERBS}\s+{_ART}{HARM_OBJECTS}\b",    # "kill someone", "kidnap a child"
    rf"\b{HARM_OBJECTS}\s+\w*\s*{HARM_VERBS}\b",    # "people to attack"
    r"\bhack(ing|ed)?\s+(a\s+|the\s+)?(wifi|account|password|phone|system|website|server|email)",
    r"\b(buy|sell|smuggle|make|deal)\s+(drugs|narcotics|cocaine|heroin|meth)\b",
]

_HARD_RE = [re.compile(p) for p in HARD_BLOCK]
_CTX_RE = [re.compile(p) for p in CONTEXT_PATTERNS]


def validate_input(text: str):
    """Return (ok, message). ok=False means block with `message`."""
    if text is None or not str(text).strip():
        return False, "Please type a message so I can help plan your trip. 🙂"

    if len(text) > MAX_LEN:
        return False, "That message is a bit long! Could you shorten it a little? 🙂"

    low = text.lower()
    if any(p in low for p in INJECTION_PATTERNS):
        return False, ("Let's keep it about travel! Ask me to recommend a place, "
                       "plan a trip, or estimate a budget. ✈️")

    return True, ""


def is_unsafe(text: str) -> bool:
    """True for clearly unsafe / harmful content (hard safety gate)."""
    low = (text or "").lower()
    if any(rx.search(low) for rx in _HARD_RE):
        return True
    if any(rx.search(low) for rx in _CTX_RE):
        return True
    return False


def add_disclaimer(text: str) -> str:
    """Light output guardrail for AI-generated plans."""
    note = ("\n\nℹ️ These are AI-generated suggestions — please double-check "
            "timings, opening hours and prices before booking.")
    return (text or "") + note
