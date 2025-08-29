import re
from typing import List
from app.schema import Packet

# Matches [cite: S1] or [cite: S1, S2, S10]
CITE_RX = re.compile(r"\[cite:\s*S\d+(?:\s*,\s*S\d+)*\]")

def validate_packet(pkt: Packet) -> List[str]:
    """
    Returns a list of human-readable validation errors.
    Empty list => packet is valid.
    """
    errors: List[str] = []

    # 1) Basic presence
    if not pkt.sections:
        errors.append("No sections present.")
        return errors

    # 2) Weights must sum to 100
    if sum(pkt.scores.weights.values()) != 100:
        errors.append("Scores.weights must sum to 100.")

    # 3) Scores must be 0..1 (pydantic already clips, but we recheck defensively)
    for name in ["novelty", "ip_strength", "clinical_feasibility", "commercial_attractiveness", "overall"]:
        val = getattr(pkt.scores, name, None)
        if not isinstance(val, (int, float)) or not (0.0 <= float(val) <= 1.0):
            errors.append(f"Score '{name}' must be a number in [0,1].")

    # Build a set of known citation IDs
    known_ids = {c.id for c in pkt.citations}

    # 4) Per-section checks
    for sec_name, sec in pkt.sections.items():
        # a) Non-empty text
        if not sec.text or not sec.text.strip():
            errors.append(f"Section '{sec_name}' has empty text.")
            continue

        # b) Has at least one [cite: ...] tag in the text
        if not CITE_RX.search(sec.text):
            errors.append(f"Section '{sec_name}' missing inline citation tag '[cite: ...]' in text.")

        # c) Citations list refers to known IDs
        for cid in sec.citations:
            if cid not in known_ids:
                errors.append(f"Section '{sec_name}' references unknown citation id '{cid}'.")

    return errors
