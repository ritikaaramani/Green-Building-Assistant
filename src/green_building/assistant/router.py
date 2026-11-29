"""What is being asked, and about which building.

Deterministic on purpose: the facts an answer is built from are chosen here by code the tests pin down, not by the
LLM, so the LLM can neither skip fetching nor fetch the wrong thing, and a question needs a single LLM call.
"""
from __future__ import annotations

import difflib
import re
from dataclasses import dataclass, field
from typing import Iterable, Optional

# intent -> keyword stems (matched on word starts, lower case). Order = priority when several match.
INTENTS: list[tuple[str, tuple[str, ...]]] = [
    ("versions", ("version", "production model", "in production", "registry", "rollback", "rolled back", "promot",
                  "champion", "candidate model", "which model is live")),
    ("recommendations", ("recommend", "save energy", "saving", "should", "improve", "reduce", "action", "advice",
                         "tips", "what can", "what to do", "fix")),
    ("anomalies", ("anomal", "unusual", "spike", "abnormal", "fault", "episode", "strange", "odd ", "weird",
                   "outlier", "irregular")),
    ("forecast", ("forecast", "predict", "next hour", "next day", "tomorrow", "expected use", "expected consumption",
                  "how much will")),
    ("performance", ("weather", "temperature", "perform", "change-point", "change point", "changepoint", "baseload",
                     "heating", "cooling", "climate", "degree")),
    ("efficiency", ("efficien", "benchmark", "peer", "band", "percentile", "intensity", "eui", "compare", "wasteful",
                    "how good")),
]
ABOUT = ("what is this project", "about this project", "what does this project", "what is the project", "4 models",
         "four models", "the models do", "what models", "what can you do", "what can you answer", "how does this work",
         "what is bdg2", "which data", "what data", "dataset", "who are you", "what are you", "help")
GREETING = re.compile(r"^\s*(hi|hello|hey|thanks|thank you|good (morning|afternoon|evening))\b[\s!.?]*$", re.I)
RANK_MOST = re.compile(r"\b(most|highest|largest|biggest|top|heaviest|greatest)\b")
RANK_EFF = re.compile(r"\b(most|least|best|worst|top)\b.*\befficien|\befficien\w*\b.*\b(most|least|best|worst|top)\b")
RANK_SUBJECT = re.compile(r"\b(which|what|list|show|name|rank)\b.*\bbuildings?\b|\bbuildings?\b.*\b(use|consume|most)\b")
USE_WORD = re.compile(r"\b(use|uses|used|using|consum\w*|demand|usage|load)\b")
DOMAIN = ("energy", "building", "meter", "kwh", "electric", "model", "efficien", "consum", "bdg2", "site", "data",
          "forecast", "anomal", "weather", "recommend", "save", "power", "gas", "steam", "water", "solar", "carbon",
          "emission", "hvac", "version", "drift", "mlops", "pipeline", "usage")
METER_WORDS: list[tuple[str, str]] = [
    ("chilled water", "chilledwater"), ("chilledwater", "chilledwater"), ("hot water", "hotwater"),
    ("hotwater", "hotwater"), ("irrigation", "irrigation"), ("solar", "solar"), ("steam", "steam"), ("gas", "gas"),
    ("electric", "electricity"), ("power", "electricity"), ("water", "water"),
]
# capitalised words that are never building names
STOP = {"what", "which", "how", "any", "the", "and", "its", "is", "are", "was", "were", "does", "did", "do", "can",
        "could", "should", "would", "will", "show", "tell", "list", "give", "model", "models", "building", "buildings",
        "energy", "efficiency", "forecast", "anomalies", "anomaly", "performance", "weather", "recommendations",
        "electricity", "gas", "steam", "water", "solar", "please", "about", "for", "in", "of", "on", "with", "this",
        "that", "project", "version", "production", "bdg2", "kwh", "and", "also", "then", "why", "when", "where",
        "who", "hi", "hello", "thanks", "compare", "against", "versus", "save", "use", "uses", "most", "least",
        "assistant", "site", "sites", "year", "years", "test", "data", "help", "explain", "i", "my", "me", "we", "our"}
ID_TOKEN = re.compile(r"\b[A-Za-z0-9]+_[A-Za-z0-9/.\-]+_[A-Za-z0-9.\-]+\b")
WORD = re.compile(r"[A-Za-z][A-Za-z0-9\-]{2,}")


@dataclass
class Resolution:
    status: str                       # exact | close | context | ambiguous | unknown | none
    building_id: Optional[str] = None
    candidates: list[str] = field(default_factory=list)
    query: Optional[str] = None       # what the user wrote that we tried to match


@dataclass
class Route:
    intent: str                       # one of INTENTS keys, rank_usage, rank_efficiency, about, summary, greeting,
    meter: Optional[str]              # off_topic, help
    resolution: Resolution


def _has(q: str, stems: Iterable[str]) -> bool:
    return any(re.search(r"(?<![a-z])" + re.escape(s), q) for s in stems)


def detect_meter(q: str) -> Optional[str]:
    ql = q.lower()
    for word, meter in METER_WORDS:
        if re.search(r"(?<![a-z])" + re.escape(word), ql):
            return meter
    return None


def detect_intent(q: str) -> Optional[str]:
    ql = " " + q.lower() + " "
    for name, stems in INTENTS:
        if _has(ql, stems):
            return name
    return None


def resolve_building(q: str, ids: list[str], sites: Optional[set[str]] = None) -> Resolution:
    """Exact ID, a close match of an ID-like token, or a building's own name (e.g. "Angel"); ambiguous when several fit."""
    if not ids:
        return Resolution("none")
    ql = q.lower()
    lower = {i.lower(): i for i in ids}
    # 1. exact ID (underscores or spaces), longest first so "Bear_assembly_Angel" beats a shorter prefix
    hits = [i for low, i in lower.items() if low in ql or low.replace("_", " ") in ql]
    if hits:
        hits.sort(key=len, reverse=True)
        return Resolution("exact", hits[0], query=hits[0])
    # 2. an ID-like token with a typo -> close match
    for tok in ID_TOKEN.findall(q):
        m = difflib.get_close_matches(tok.lower(), list(lower), n=5, cutoff=0.8)
        if not m:
            return Resolution("unknown", query=tok)
        scores = [difflib.SequenceMatcher(None, tok.lower(), x).ratio() for x in m]
        close = [lower[x] for x, s in zip(m, scores) if s >= scores[0] - 0.02]
        if len(close) == 1:
            return Resolution("close", close[0], query=tok)
        return Resolution("ambiguous", candidates=close, query=tok)
    # 3. a building's own name (last part of the ID), narrowed by a site or usage word in the question
    sites_l = {s.lower() for s in (sites or set())}
    words = [w for w in WORD.findall(q) if w[0].isupper() and w.lower() not in STOP and w.lower() not in sites_l]
    by_name: dict[str, list[str]] = {}
    for i in ids:
        by_name.setdefault(i.rsplit("_", 1)[-1].lower(), []).append(i)
    for w in words:
        cand = by_name.get(w.lower())
        if not cand:
            continue
        narrowed = [c for c in cand if any(part.lower() in ql for part in c.split("_")[:2] if len(part) > 2)]
        cand = narrowed or cand
        if len(cand) == 1:
            return Resolution("close", cand[0], query=w)
        return Resolution("ambiguous", candidates=sorted(cand)[:8], query=w)
    return Resolution("none")


def route(q: str, ids: list[str], sites: Optional[set[str]] = None, context_building: Optional[str] = None) -> Route:
    ql = q.lower()
    meter = detect_meter(q)
    res = resolve_building(q, ids, sites)
    if res.status == "none" and context_building and context_building in set(ids):
        res = Resolution("context", context_building)
    has_own_building = res.status in ("exact", "close", "ambiguous", "unknown")
    if GREETING.match(q):
        return Route("greeting", meter, res)
    if not has_own_building and RANK_EFF.search(ql) and "building" in ql:
        return Route("rank_efficiency", meter, Resolution("none"))
    if not has_own_building and RANK_SUBJECT.search(ql) and RANK_MOST.search(ql) and (USE_WORD.search(ql) or meter):
        return Route("rank_usage", meter or "electricity", Resolution("none"))
    intent = detect_intent(q)
    if intent == "versions":
        return Route("versions", meter, Resolution("none"))
    if intent is None and not has_own_building and _has(ql, ABOUT):
        return Route("about", meter, Resolution("none"))
    if intent is None and has_own_building:   # a building named, nothing else asked: its overview (or a clarification)
        return Route("summary", meter, res)
    if intent is None:
        if not _has(ql, DOMAIN):
            return Route("off_topic", meter, Resolution("none"))
        if res.status == "context" and re.search(r"\b(it|its|this|that|the building|more)\b", ql):
            return Route("summary", meter, res)
        return Route("help", meter, Resolution("none"))
    return Route(intent, meter, res)
