# app/pipeline.py
from typing import Tuple, Dict
from app.extractors import fetch_page
from app.validator import validate_packet
from app.schema import Packet, Meta, Section, Citation, Scores
from app.json_source import build_source_from_json_bytes
from app.writer import write_exec_summary_from_source, write_sections_from_single_source
from app.scorer import score_basic, score_packet



# -----------------------------
# URL-based pipeline (S1 = the URL)
# -----------------------------

async def _build_packet(asset_url: str) -> Tuple[Packet, list[str]]:
    """
    Build a minimal Packet from a single remote source (S1) and validate it.
    Returns (packet, errors).
    """
    # 1) Fetch S1 from the web
    s1 = await fetch_page(asset_url)
    source_id = "S1"

    # Build a proper source dict for the writer/LLM
    s1_source: Dict[str, str] = {
        "title": s1.get("title") or asset_url,
        "text": s1.get("text", ""),
        "snippet": s1.get("snippet", ""),
        "url": asset_url,
        "fields": {},  # none for URL mode (yet)
    }

    # 2) Write exec summary (LLM if configured; fallback otherwise)
    exec_text = write_exec_summary_from_source(source_id, s1_source)

    # 3) Assemble packet (use placeholder scores first)
    pkt = Packet(
        meta=Meta(asset_title=s1_source["title"]),
        sections={
            "exec_summary": Section(text=exec_text, citations=[source_id])
        },
        citations=[
            Citation(id=source_id, url=asset_url, title=s1_source["title"], snippet=s1_source["snippet"])
        ],
        scores=Scores(**score_basic()),   # placeholder; compute real scores next
    )

    # 3b) Now compute real scores from the built packet
    pkt.scores = Scores(**score_packet(pkt))

    # 4) Validate
    errors = validate_packet(pkt)
    return pkt, errors


async def run_diligence(asset_url: str) -> Packet:
    """
    Orchestrates the MVP pipeline from a URL.
    """
    pkt, errors = await _build_packet(asset_url)

    # Simple retry if a citation tag is missing
    if errors:
        missing_cite = any("missing inline citation" in e.lower() for e in errors)
        if missing_cite:
            sec = pkt.sections.get("exec_summary")
            if sec and "[cite:" not in sec.text:
                sec.text = sec.text.strip() + " [cite: S1]"
            errors = validate_packet(pkt)

    if errors:
        # last resort
        pkt.sections["exec_summary"].text = "Insufficient evidence. [cite: S1]"

    return pkt


# -----------------------------------
# JSON/local-source-based flow (S1 = uploaded record)
# -----------------------------------

def _build_packet_from_source_dict(source: Dict[str, str]) -> Tuple[Packet, list[str]]:
    """
    Build a Packet from a prepared local source dict:
      { "title": str, "text": str, "snippet": str, "url": str, "fields": {...} }
    Returns (packet, errors). S1 will be the local pseudo-URL.
    """
    source_id = "S1"
    url = source.get("url") or "local://uploaded.json#0"
    title = source.get("title") or url
    snippet = source.get("snippet", "")

    # Use the strict LLM writer (falls back if no key)
    exec_text = write_exec_summary_from_source(source_id, source)

    # Build packet with placeholder scores first
    pkt = Packet(
        meta=Meta(asset_title=title),
        sections={
            "exec_summary": Section(text=exec_text, citations=[source_id])
        },
        citations=[
            Citation(id=source_id, url=url, title=title, snippet=snippet)
        ],
        scores=Scores(**score_basic()),

    )

    # Compute real scores
    pkt.scores = Scores(**score_packet(pkt))


    errors = validate_packet(pkt)
    return pkt, errors


async def run_diligence_from_source(source: Dict[str, str]) -> Packet:
    """
    Same orchestration as URL path, but using a pre-built local source dict.
    """
    pkt, errors = _build_packet_from_source_dict(source)

    if errors:
        missing_cite = any("missing inline citation" in e.lower() for e in errors)
        if missing_cite:
            sec = pkt.sections.get("exec_summary")
            if sec and "[cite:" not in sec.text:
                sec.text = sec.text.strip() + " [cite: S1]"
            errors = validate_packet(pkt)

    if errors:
        pkt.sections["exec_summary"].text = "Insufficient evidence. [cite: S1]"

    return pkt


async def run_diligence_from_json_bytes(data: bytes, record_index: int = 0) -> Packet:
    """
    Prompt-only MVP: build S1 from JSON, then have the LLM produce all sections from that single source.
    No web, no RAG.
    """
    s1 = build_source_from_json_bytes(data, record_index=record_index)
    source_id = "S1"
    title = (s1.get("title") or "Asset").strip()
    url = s1.get("url") or "local://uploaded.json#0"
    snippet = s1.get("snippet") or ""

    # Prompt-only: generate all sections from S1
    sec_map = write_sections_from_single_source(source_id, s1)

    sections = {
        "exec_summary":      Section(text=sec_map["exec_summary"],      citations=[source_id]),
        "unmet_need":        Section(text=sec_map["unmet_need"],        citations=[source_id]),
        "moa_indication_ta": Section(text=sec_map["moa_indication_ta"], citations=[source_id]),
        "market":            Section(text=sec_map["market"],            citations=[source_id]),
        "competition":       Section(text=sec_map["competition"],       citations=[source_id]),
        "ip":                Section(text=sec_map["ip"],                citations=[source_id]),
        "prelim_results":    Section(text=sec_map["prelim_results"],    citations=[source_id]),
        "milestones":        Section(text=sec_map["milestones"],        citations=[source_id]),
        "commercialization": Section(text=sec_map["commercialization"], citations=[source_id]),
    }

    citations = [
        Citation(id=source_id, url=url, title=title, snippet=snippet)
    ]

    # Build packet with placeholder scores first
    pkt = Packet(
        meta=Meta(asset_title=title),
        sections=sections,
        citations=citations,
        scores=Scores(**score_basic()),

    )

    # Compute real scores
    pkt.scores = Scores(**score_packet(pkt))

    # Validate & patch if needed
    errors = validate_packet(pkt)
    if errors:
        for sec in pkt.sections.values():
            if "[cite:" not in sec.text:
                sec.text = sec.text.strip() + " [cite: S1]"
        errors = validate_packet(pkt)

    return pkt
