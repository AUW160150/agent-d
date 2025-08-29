# app/writer.py
from __future__ import annotations
import os
import re
from textwrap import shorten
from typing import Dict, Optional, List
from dotenv import load_dotenv
load_dotenv()


NO_EVIDENCE = "Insufficient evidence."
CITE_RX = re.compile(r"\[cite:\s*S\d+(?:\s*,\s*S\d+)*\]")

# --- OpenAI setup (optional; we fallback if key missing) ---
_OPENAI_KEY = os.getenv("OPENAI_API_KEY")
_OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
_OPENAI_MAX_TOKENS = int(os.getenv("OPENAI_MAX_TOKENS", "600"))

_client = None
if _OPENAI_KEY:
    try:
        from openai import OpenAI
        _client = OpenAI()
    except Exception:
        _client = None  # will fallback

# ---------- helpers ----------

def _to_str(s: Optional[str]) -> str:
    return (s or "").strip()

def _facts_from_fields(fields: Optional[Dict[str, str]]) -> List[str]:
    if not fields: return []
    facts = []
    if _to_str(fields.get("post_date")):
        facts.append(f"Posted: {fields['post_date']}")
    if _to_str(fields.get("organizations")):
        facts.append(f"Organizations: {fields['organizations']}")
    if _to_str(fields.get("researchers")):
        facts.append(f"Researchers: {fields['researchers']}")
    if _to_str(fields.get("abstract")):
        facts.append(f"Abstract: {fields['abstract']}")
    if _to_str(fields.get("benefit")):
        facts.append(f"Benefit: {fields['benefit']}")
    if _to_str(fields.get("market")):
        facts.append(f"Market/Application: {fields['market']}")
    return facts

def _split_paragraphs(text: str) -> List[str]:
    parts = [p.strip() for p in re.split(r"\n{2,}", text or "") if p.strip()]
    if not parts and text.strip():
        parts = [text.strip()]
    return parts

def _ensure_citations(text: str, source_ids: List[str]) -> str:
    """
    Ensure EVERY paragraph ends with a [cite: S#(,S#)*] tag.
    If none present, append using provided source_ids.
    """
    if not source_ids:
        source_ids = ["S1"]
    cite_tag = "[cite: " + ",".join(source_ids) + "]"

    paras = _split_paragraphs(text)
    fixed = []
    for p in paras:
        if not CITE_RX.search(p):
            if p.endswith("."):
                fixed.append(p + " " + cite_tag)
            else:
                fixed.append(p + " " + cite_tag)
        else:
            fixed.append(p)
    out = "\n\n".join(fixed).strip()
    # if we somehow ended with no paragraphs, return minimal
    return out or (NO_EVIDENCE + f" {cite_tag}")

# ---------- deterministic fallback writer ----------

def _fallback_exec_summary(source_id: str, source_text: str, fields: Optional[Dict[str, str]] = None) -> str:
    """
    Deterministic, no-LLM: build 1–2 short paragraphs from fields/text and force citation.
    """
    if not _to_str(source_text) and not fields:
        return f"{NO_EVIDENCE} [cite: {source_id}]"

    facts = _facts_from_fields(fields or {})
    base = " ".join(facts) if facts else _to_str(source_text)
    body = shorten(" ".join(base.split()), width=900, placeholder=" …")
    # Build at least one paragraph
    text = body if body else NO_EVIDENCE
    return _ensure_citations(text, [source_id])

# ---------- LLM writer (prompt engineered) ----------

def _llm_exec_summary(source_id: str, title: str, fields: Optional[Dict[str, str]], evidence_text: str) -> Optional[str]:
    """
    Uses OpenAI (low temp) to write a 2–3 paragraph executive summary using ONLY provided evidence.
    Returns text or None on failure.
    """
    if _client is None or not _OPENAI_KEY:
        return None  # no LLM configured

    # Trim evidence to a safe size
    ev = _to_str(evidence_text)[:8000]  # crude clip to stay within token budget
    facts = "\n".join(_facts_from_fields(fields or {})) or "None provided."

    system = (
        "You are an analyst writing a due diligence Executive Summary. "
        "Use ONLY the provided evidence. Do NOT invent facts. "
        "Every paragraph MUST end with a citation tag in the exact format: [cite: S1] or [cite: S1,S2]. "
        "If evidence is missing, write 'Insufficient evidence.' and still include a citation tag."
    )

    user = (
        f"Section: Executive Summary\n"
        f"Asset Title: {title}\n\n"
        f"Objective:\n"
        f"- Summarize what the technology is, the unmet need, mechanism/approach, main indication/TA, and potential applications.\n"
        f"- Be concise (2–3 paragraphs), clear, and non-hype.\n\n"
        f"Facts (structured):\n{facts}\n\n"
        f"Evidence (S1 excerpts – cite as [cite: S1]):\n{ev}\n\n"
        f"Requirements:\n"
        f"1) Use ONLY the information in Facts/Evidence.\n"
        f"2) Every paragraph MUST end with a citation tag, e.g., [cite: S1].\n"
        f"3) No tables, no bullet points; paragraph prose only.\n"
        f"4) If specific details are missing, write 'Insufficient evidence.'\n"
    )

    try:
        # Prefer chat.completions for broad compatibility
        resp = _client.chat.completions.create(
            model=_OPENAI_MODEL,
            temperature=0.1,
            max_tokens=_OPENAI_MAX_TOKENS,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        )
        text = resp.choices[0].message.content or ""
        text = text.strip()
        if not text:
            return None
        # Enforce citation rule post-hoc in case the model slips
        text = _ensure_citations(text, [source_id])
        return text
    except Exception as e:
        print(f"[LLM ERROR] {e}")
        return None

# ---------- public API ----------

def write_exec_summary_from_source(source_id: str, source: Dict[str, str]) -> str:
    """
    Preferred entry point. Tries LLM; falls back to deterministic writer.
    `source` is a dict with at least: title, text, and optional fields.
    """
    title = _to_str(source.get("title")) or f"Source {source_id}"
    text = _to_str(source.get("text"))
    fields = source.get("fields") if isinstance(source.get("fields"), dict) else None

    # Try LLM
    llm_text = _llm_exec_summary(source_id, title, fields, text)
    if llm_text:
        return llm_text

    # Fallback
    return _fallback_exec_summary(source_id, text, fields)

def llm_status() -> dict:
    return {
        "has_key": bool(_OPENAI_KEY),
        "client_ready": _client is not None,
        "model": _OPENAI_MODEL,
        "max_tokens": _OPENAI_MAX_TOKENS,
    }


# Legacy function kept for compatibility (URL path still calls this)
def draft_exec_summary(source_id: str, source_text: str) -> str:
    return _fallback_exec_summary(source_id, source_text, None)


# ---- ADD: prompt-only, multi-section writer (no RAG) ----
import json

def write_sections_from_single_source(source_id: str, source: Dict[str, str]) -> Dict[str, str]:
    """
    Prompt-only approach: use ONLY 'source' (title, fields, text) to write all diligence sections.
    Returns a dict: { section_name: text, ... }.
    Every paragraph MUST end with [cite: S1]. If evidence is missing, the section MUST be
    'Insufficient evidence. [cite: S1]'.
    """
    title = _to_str(source.get("title")) or f"Source {source_id}"
    text  = _to_str(source.get("text"))
    fields = source.get("fields") if isinstance(source.get("fields"), dict) else {}

    # If there is literally no content at all, short-circuit with all "insufficient evidence".
    any_content = any([text, fields.get("abstract"), fields.get("benefit"), fields.get("market"),
                       fields.get("organizations"), fields.get("researchers"), fields.get("post_date")])
    if not any_content and (_client is None or not _OPENAI_KEY):
        return {
            "exec_summary": f"{NO_EVIDENCE} [cite: {source_id}]",
            "unmet_need": f"{NO_EVIDENCE} [cite: {source_id}]",
            "moa_indication_ta": f"{NO_EVIDENCE} [cite: {source_id}]",
            "market": f"{NO_EVIDENCE} [cite: {source_id}]",
            "competition": f"{NO_EVIDENCE} [cite: {source_id}]",
            "ip": f"{NO_EVIDENCE} [cite: {source_id}]",
            "prelim_results": f"{NO_EVIDENCE} [cite: {source_id}]",
            "milestones": f"{NO_EVIDENCE} [cite: {source_id}]",
            "commercialization": f"{NO_EVIDENCE} [cite: {source_id}]",
        }

    # Build structured facts block (same as before)
    facts_lines = _facts_from_fields(fields)
    facts = "\n".join(facts_lines) if facts_lines else "None provided."
    evidence = text[:8000] if text else ""  # keep it bounded

    if _client is None or not _OPENAI_KEY:
        # Deterministic fallback: stitch minimal content with citations
        base = " ".join((facts + " " + evidence).split())[:900] if (facts != "None provided." or evidence) else NO_EVIDENCE
        stitched = _ensure_citations(base, [source_id])
        return {
            "exec_summary": stitched,
            "unmet_need": f"{NO_EVIDENCE} [cite: {source_id}]",
            "moa_indication_ta": f"{NO_EVIDENCE} [cite: {source_id}]",
            "market": f"{NO_EVIDENCE} [cite: {source_id}]",
            "competition": f"{NO_EVIDENCE} [cite: {source_id}]",
            "ip": f"{NO_EVIDENCE} [cite: {source_id}]",
            "prelim_results": f"{NO_EVIDENCE} [cite: {source_id}]",
            "milestones": f"{NO_EVIDENCE} [cite: {source_id}]",
            "commercialization": f"{NO_EVIDENCE} [cite: {source_id}]",
        }

    # STRICT PROMPTS
    system = (
        "You are a senior diligence analyst. You must use ONLY the provided Asset facts and evidence. "
        "Do not use prior knowledge or the open web. Do not invent facts. "
        "Every paragraph in every section MUST end with a citation tag in the exact format [cite: S1]. "
        "If specific evidence for a section is missing, DO NOT make claims. Instead, produce a structured analytic note "
        "with the following sub-blocks as prose paragraphs (each ending with [cite: S1]): "
        "1) What we know from S1; 2) Critical unknowns; 3) Due-diligence tasks; 4) Key risks; 5) Suggested next steps. "
        "Be concise, precise, and non-hype."
    )

    # We ask for ONE JSON object back, no markdown, no commentary
    user = (
        f"Asset Title: {title}\n\n"
        f"ASSET FACTS (from the JSON record):\n{facts}\n\n"
        f"EVIDENCE (verbatim excerpts from the JSON record; you may only cite S1):\n{evidence}\n\n"
        f"Task: Produce a due diligence packet from ONLY the content above. "
        f"For each section, if evidence is sufficient, write 1–3 short paragraphs of factual content, with each paragraph ending in [cite: S1]. "
        f"If evidence is not sufficient for a section, DO NOT write 'Insufficient evidence.' Instead, return a structured analytic note as prose with the following sequence, "
        f"each as its own paragraph and each ending in [cite: S1]: "
        f"'What we know from S1:' <one sentence>; "
        f"'Critical unknowns:' <one sentence>; "
        f"'Due-diligence tasks:' <one sentence>; "
        f"'Key risks:' <one sentence>; "
        f"'Suggested next steps:' <one sentence>. "
        f"Never claim specifics you cannot support with S1.\n\n"
        f"Sections to produce (keys in the JSON response):\n"
        f"- exec_summary: what it is, why it matters (unmet need), approach/mechanism, nearest indication/TA, potential applications.\n"
        f"- unmet_need: problem today and limits of current solutions.\n"
        f"- moa_indication_ta: mechanism/approach, main indication, therapeutic area.\n"
        f"- market: directional market context & potential (qualitative if numbers absent).\n"
        f"- competition: relevant competitor/alternative classes (qualitative if thin).\n"
        f"- ip: IP/novelty observations (qualitative if thin; avoid legal opinions).\n"
        f"- prelim_results: any data/results explicitly present in S1.\n"
        f"- milestones: next 3–5 research/translation steps appropriate to S1 context.\n"
        f"- commercialization: plausible commercialization routes appropriate to S1 context.\n\n"
        f"OUTPUT FORMAT (critical):\n"
        f"- Return ONLY a single minified JSON object with these 9 keys exactly.\n"
        f"- Each value MUST be a string (no arrays, no objects). No markdown. No extra keys.\n"
    )

    try:
        resp = _client.chat.completions.create(
            model=_OPENAI_MODEL,
            temperature=0.1,
            max_tokens=_OPENAI_MAX_TOKENS,
            messages=[{"role":"system","content":system},{"role":"user","content":user}],
        )
        raw = (resp.choices[0].message.content or "").strip()
        # attempt to parse JSON; be strict
        data = json.loads(raw)
        # enforce sections and citations post-hoc
        want_keys = [
            "exec_summary","unmet_need","moa_indication_ta","market",
            "competition","ip","prelim_results","milestones","commercialization"
        ]
        out: Dict[str, str] = {}
        for k in want_keys:
            v = _to_str(data.get(k))
            if not v:
                v = f"{NO_EVIDENCE} [cite: {source_id}]"
            v = _ensure_citations(v, [source_id])
            out[k] = v
        return out
    except Exception as e:
        print(f"[LLM PACKET ERROR] {e}")
        # safe deterministic fallback
        stitched = _ensure_citations((" ".join((facts + " " + evidence).split())[:900]) or NO_EVIDENCE, [source_id])
        return {
            "exec_summary": stitched,
            "unmet_need": f"{NO_EVIDENCE} [cite: {source_id}]",
            "moa_indication_ta": f"{NO_EVIDENCE} [cite: {source_id}]",
            "market": f"{NO_EVIDENCE} [cite: {source_id}]",
            "competition": f"{NO_EVIDENCE} [cite: {source_id}]",
            "ip": f"{NO_EVIDENCE} [cite: {source_id}]",
            "prelim_results": f"{NO_EVIDENCE} [cite: {source_id}]",
            "milestones": f"{NO_EVIDENCE} [cite: {source_id}]",
            "commercialization": f"{NO_EVIDENCE} [cite: {source_id}]",
        }

