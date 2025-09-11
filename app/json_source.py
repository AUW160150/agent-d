# app/json_source.py
from __future__ import annotations
import json
from typing import Any, Dict

def _safe_join(parts):
    return " ".join([p.strip() for p in parts if isinstance(p, str) and p.strip()])

def build_source_from_json_bytes(data: bytes, record_index: int = 0) -> Dict[str, str]:
    """
    Parse the uploaded JSON array and return a dict compatible with our pipeline:
      { "title": str, "text": str, "snippet": str, "url": str }
    record_index is 0-based.
    """
    records = json.loads(data.decode("utf-8", errors="ignore"))
    if not isinstance(records, list) or len(records) == 0:
        raise ValueError("JSON must be a non-empty array")

    if record_index < 0 or record_index >= len(records):
        raise IndexError(f"record_index {record_index} out of range (0..{len(records)-1})")

    rec = records[record_index]
    details = rec.get("details", {}) if isinstance(rec, dict) else {}

    title = details.get("title") or "Untitled Asset"
    post_date = details.get("post_date") or ""
    abstract = details.get("abstract") or ""
    benefit = details.get("benefit") or ""
    market = details.get("market_application") or ""
    pubs = details.get("publications") or {}
    pub_text = pubs.get("text") or ""
    researchers = details.get("researchers") or []
    orgs = details.get("organizations") or []

    org_names = ", ".join([o.get("name","") for o in orgs if isinstance(o, dict)])
    researcher_list = ", ".join([r for r in researchers if isinstance(r, str)])

    # Construct a readable “body text” for the writer
    body_parts = [
        title,
        f"Posted: {post_date}" if post_date else "",
        f"Organizations: {org_names}" if org_names else "",
        f"Researchers: {researcher_list}" if researcher_list else "",
        abstract,
        benefit,
        market,
        pub_text,
    ]
    text = _safe_join(body_parts)
    snippet = (text[:300] + "…") if text else ""

    # Pseudo-URL to identify this local source in citations
    url = f"local://uploaded.json#{record_index}"

    return {"title": title, "text": text, "snippet": snippet, "url": url}
