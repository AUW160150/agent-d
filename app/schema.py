from __future__ import annotations
from pydantic import BaseModel, Field, field_validator
from typing import List, Dict, Optional
from datetime import datetime, timezone

# Weights Bryson asked for (sum to 100)
WEIGHTS: Dict[str, int] = {
    "novelty": 25,
    "ip_strength": 25,
    "clinical_feasibility": 30,
    "commercial_attractiveness": 20,
}

class Citation(BaseModel):
    id: str                      # e.g., "S1"
    url: str
    title: str
    snippet: Optional[str] = ""  # short preview
    loc: Optional[str] = None    # optional page/section hint

class Section(BaseModel):
    text: str                    # paragraphs; each should end with [cite: S#,...]
    citations: List[str]         # e.g., ["S1","S2"]

class Meta(BaseModel):
    asset_title: str
    institution: str = ""
    primary_indication: str = ""
    ta: str = ""
    date_generated: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

class Scores(BaseModel):
    novelty: float = 0.0
    ip_strength: float = 0.0
    clinical_feasibility: float = 0.0
    commercial_attractiveness: float = 0.0
    overall: float = 0.0
    weights: Dict[str, int] = Field(default=WEIGHTS)
    explainers: Dict[str, str] = Field(default_factory=dict)

    # Ensure every score is clipped to [0,1]
    @field_validator(
        "novelty",
        "ip_strength",
        "clinical_feasibility",
        "commercial_attractiveness",
        "overall",
        mode="before",
    )
    @classmethod
    def _bounded(cls, v):
        try:
            x = float(v)
        except Exception:
            x = 0.0
        if x < 0.0:
            return 0.0
        if x > 1.0:
            return 1.0
        return x

class Packet(BaseModel):
    version: str = "0.1.0"
    meta: Meta
    sections: Dict[str, Section]                # e.g., {"exec_summary": Section(...)}
    scores: Scores
    citations: List[Citation]
    disclaimer: str = "Advisory use only. Not legal FTO."
