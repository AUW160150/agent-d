# app/scorer.py
from __future__ import annotations
from typing import Dict, List, Tuple
from app.schema import Packet

# We keep the same weights you used in the TDD
WEIGHTS = {
    "novelty": 25,
    "ip_strength": 25,
    "clinical_feasibility": 30,
    "commercial_attractiveness": 20,
}

def _clip01(x: float) -> float:
    try:
        xf = float(x)
    except Exception:
        return 0.0
    return 0.0 if xf < 0 else 1.0 if xf > 1 else xf

def _has_kw(text: str, kws: List[str]) -> bool:
    t = (text or "").lower()
    return any(kw in t for kw in kws)

def _count_kw(text: str, kws: List[str]) -> int:
    t = (text or "").lower()
    return sum(1 for kw in kws if kw in t)

def _len_score(text: str, cuts: Tuple[int,int]=(200, 800)) -> float:
    """
    Cheap proxy for evidence amount.
    <200 chars => ~0.1; 200-800 => 0.3-0.6; >800 => ~0.8
    """
    n = len(text or "")
    if n <= 0: return 0.0
    if n < cuts[0]: return 0.1
    if n > cuts[1]: return 0.8
    lo, hi = cuts
    return 0.3 + (0.6 - 0.3) * ((n - lo) / max(1, (hi - lo)))

def _domain_flags(citations) -> Dict[str, bool]:
    flags = {
        "has_patent": False,     # google patents, uspto, espacenet
        "has_pubmed": False,     # pubmed
        "has_trials": False,     # clinicaltrials.gov
        "has_otl": False,        # university tech transfer page
    }
    for c in citations or []:
        u = (c.url or "").lower()
        if any(d in u for d in ["patents.google.com", "uspto.gov", "espacenet", "epo.org"]):
            flags["has_patent"] = True
        if "pubmed.ncbi.nlm.nih.gov" in u:
            flags["has_pubmed"] = True
        if "clinicaltrials.gov" in u:
            flags["has_trials"] = True
        if any(d in u for d in ["tlo.", "otd.", "techtransfer", "licensing", "innovation", "techfinder", "available-technologies"]):
            flags["has_otl"] = True
    return flags

# ---- SAFE ACCESSORS (fix your error) ----
def _sec_text(pkt: Packet, key: str) -> str:
    sec = pkt.sections.get(key)
    return sec.text if sec and isinstance(sec.text, str) else ""

# ---- SCORERS ----
def _score_novelty(pkt: Packet) -> Tuple[float, str]:
    flags = _domain_flags(pkt.citations)
    exec_len = _len_score(_sec_text(pkt, "exec_summary"))
    ip_text = _sec_text(pkt, "ip")
    ip_len = _len_score(ip_text)
    novelty_terms = ["novel", "first-in-class", "first in class", "innovative", "new class", "new mechanism"]
    has_terms = 1.0 if _has_kw(_sec_text(pkt, "exec_summary") + " " + ip_text, novelty_terms) else 0.0

    score = 0.1 + 0.2*exec_len + 0.2*ip_len + 0.2*has_terms + (0.2 if flags["has_patent"] else 0.0)
    score = _clip01(score)
    expl = []
    if flags["has_patent"]: expl.append("Patent source present")
    if has_terms: expl.append("Text claims novelty")
    if ip_len > 0.3: expl.append("Non-trivial IP section length")
    if exec_len < 0.3 and not flags["has_patent"]: expl.append("Thin evidence for novelty")
    return score, (", ".join(expl) or "Sparse signals; provisional score")

def _score_ip_strength(pkt: Packet) -> Tuple[float, str]:
    flags = _domain_flags(pkt.citations)
    ip_text = _sec_text(pkt, "ip").lower()
    ip_len = _len_score(ip_text)
    grant_terms = ["granted", "issued", "allowed"]
    claim_terms = ["independent claim", "claims", "broad claim", "claim scope"]
    juris_terms = [" us ", " ep ", " jp ", " cn ", " eu "]

    has_grant = _has_kw(ip_text, grant_terms)
    has_claims = _has_kw(ip_text, claim_terms)
    juris_hits = sum(1 for t in juris_terms if t in f" {ip_text} ")
    juris_bonus = 0.1 if juris_hits >= 2 else 0.0

    score = 0.1 + 0.3*(1.0 if flags["has_patent"] else 0.0) + 0.2*(1.0 if has_grant else 0.0) \
            + 0.2*(1.0 if has_claims else 0.0) + 0.2*ip_len + juris_bonus
    score = _clip01(score)
    expl = []
    if flags["has_patent"]: expl.append("Patent source present")
    if has_grant: expl.append("Grant/issue language present")
    if has_claims: expl.append("Claim scope discussed")
    if juris_bonus > 0: expl.append("Multiple jurisdictions indicated")
    if score < 0.3: expl.append("Weak IP evidence")
    return score, (", ".join(expl) or "Sparse signals; provisional score")

def _score_clinical(pkt: Packet) -> Tuple[float, str]:
    flags = _domain_flags(pkt.citations)
    clin_text = " ".join([_sec_text(pkt, "clinical"), _sec_text(pkt, "exec_summary")]).lower()
    clin_len = _len_score(clin_text)

    has_trials = flags["has_trials"]
    phase2p = _has_kw(clin_text, ["phase ii", "phase 2", "phase iii", "phase 3"])
    phase1 = _has_kw(clin_text, ["phase i", "phase 1"])
    preclin = _has_kw(clin_text, ["preclinical", "in vivo", "in vitro", "animal model", "mouse", "rodent"])

    score = 0.05 + 0.3*(1.0 if has_trials else 0.0) + 0.3*(1.0 if phase2p else (0.2 if phase1 else 0.0)) + 0.25*clin_len
    if preclin and not has_trials and not phase1 and not phase2p:
        score = min(score, 0.3)
    score = _clip01(score)

    expl = []
    if has_trials: expl.append("ClinicalTrials source present")
    if phase2p: expl.append("Phase II/III signals")
    elif phase1: expl.append("Phase I signal")
    if preclin and not has_trials: expl.append("Preclinical-only evidence")
    if score < 0.2: expl.append("Minimal clinical evidence")
    return score, (", ".join(expl) or "Sparse signals; provisional score")

def _score_commercial(pkt: Packet) -> Tuple[float, str]:
    market_text = _sec_text(pkt, "market")
    comp_text = _sec_text(pkt, "competition")
    exec_text = _sec_text(pkt, "exec_summary")
    m_len = _len_score(market_text)
    c_len = _len_score(comp_text)

    market_terms = ["market", "tam", "sam", "payer", "reimbursement", "adoption", "pricing", "cost", "stakeholder"]
    unmet_terms = ["unmet need", "unmet", "need", "burden", "gap"]
    has_market_terms = 1.0 if _has_kw(market_text, market_terms) else 0.0
    has_unmet = 1.0 if _has_kw(exec_text, unmet_terms) else 0.0

    score = 0.1 + 0.45*m_len + 0.15*has_market_terms + 0.1*has_unmet + 0.2*c_len
    score = _clip01(score)
    expl = []
    if has_market_terms: expl.append("Market framing present")
    if has_unmet: expl.append("Unmet-need framing present")
    if c_len > 0.3: expl.append("Competitive context present")
    if score < 0.3: expl.append("Thin commercial discussion")
    return score, (", ".join(expl) or "Sparse signals; provisional score")

def score_packet(pkt: Packet) -> Dict:
    nov, nov_exp = _score_novelty(pkt)
    ip, ip_exp = _score_ip_strength(pkt)
    clin, clin_exp = _score_clinical(pkt)
    comm, comm_exp = _score_commercial(pkt)

    weights = WEIGHTS
    total_w = float(sum(weights.values()))
    overall = _clip01(
        (nov*weights["novelty"] + ip*weights["ip_strength"] + clin*weights["clinical_feasibility"] + comm*weights["commercial_attractiveness"])
        / max(1.0, total_w)
    )

    return {
        "novelty": nov,
        "ip_strength": ip,
        "clinical_feasibility": clin,
        "commercial_attractiveness": comm,
        "overall": overall,
        "weights": weights,
        "explainers": {
            "novelty": nov_exp,
            "ip_strength": ip_exp,
            "clinical_feasibility": clin_exp,
            "commercial_attractiveness": comm_exp,
        },
    }

def score_basic():
    return {
        "novelty": 0.0,
        "ip_strength": 0.0,
        "clinical_feasibility": 0.0,
        "commercial_attractiveness": 0.0,
        "overall": 0.0,
        "weights": WEIGHTS,
        "explainers": {
            "novelty": "MVP default.",
            "ip_strength": "MVP default.",
            "clinical_feasibility": "MVP default.",
            "commercial_attractiveness": "MVP default.",
        },
    }
