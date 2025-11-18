"""
rx_verifier.py

Single-file demo implementation:
- FastAPI API (app) with endpoint /analyze/prescription
- Streamlit UI using the same analysis functions
Run as API:    uvicorn rx_verifier:app --reload
Run as UI:     streamlit run rx_verifier.py
"""

from typing import List, Optional, Dict, Any, Tuple
from pydantic import BaseModel, Field
from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from uuid import uuid4
from datetime import datetime
import re
import io
from PIL import Image
import base64

# Try optional imports (pytesseract) — not required for demo
try:
    import pytesseract
except Exception:
    pytesseract = None

# -------------------------
# Demo knowledge base
# -------------------------
# Minimal drug database for demonstration. Replace with RxNorm/DrugBank/DrugCentral for production.
DRUG_DB = {
    "paracetamol": {
        "id": "DB_PARACETAMOL",
        "name": "Paracetamol",
        "class": "analgesic",
        "adult_dose": "500-1000 mg every 4-6 hours (max 4000 mg/day)",
        "pediatric_mg_per_kg": {"min": 10, "max": 15},  # mg/kg per dose
        "formulations": ["tablet", "syrup"]
    },
    "amoxicillin": {
        "id": "DB_AMOX",
        "name": "Amoxicillin",
        "class": "antibiotic_penicillin",
        "adult_dose": "250-500 mg every 8 hours",
        "pediatric_mg_per_kg": {"min": 20, "max": 40},
        "formulations": ["tablet", "capsule", "suspension"]
    },
    "ibuprofen": {
        "id": "DB_IBU",
        "name": "Ibuprofen",
        "class": "nsai",
        "adult_dose": "200-400 mg every 4-6 hours (max 1200 mg/day OTC)",
        "pediatric_mg_per_kg": {"min": 5, "max": 10},
        "formulations": ["tablet", "suspension"]
    },
    "warfarin": {
        "id": "DB_WARF",
        "name": "Warfarin",
        "class": "anticoagulant",
        "adult_dose": "Individualized; typical 2-10 mg daily (monitor INR)",
        "pediatric_mg_per_kg": {"min": 0.1, "max": 0.2},
        "formulations": ["tablet"]
    },
    "aspirin": {
        "id": "DB_ASP",
        "name": "Aspirin",
        "class": "antiplatelet",
        "adult_dose": "75-325 mg daily for antiplatelet",
        "pediatric_mg_per_kg": {"min": None, "max": None},  # avoid in children (Reye risk)
        "formulations": ["tablet"]
    },
    "metformin": {
        "id": "DB_MET",
        "name": "Metformin",
        "class": "antidiabetic_biguanide",
        "adult_dose": "500-1000 mg twice daily",
        "pediatric_mg_per_kg": {"min": None, "max": None},
        "formulations": ["tablet"]
    }
}

# Interaction matrix: tuple(sorted(drug1, drug2)) -> dict(severity, description)
# Severity: "major", "moderate", "minor"
INTERACTION_DB = {
    tuple(sorted(("warfarin", "aspirin"))): {
        "severity": "major",
        "description": "Increased bleeding risk; avoid or monitor closely."
    },
    tuple(sorted(("warfarin", "ibuprofen"))): {
        "severity": "major",
        "description": "NSAIDs may increase bleeding risk with warfarin."
    },
    tuple(sorted(("amoxicillin", "warfarin"))): {
        "severity": "moderate",
        "description": "Some antibiotics may potentiate warfarin anticoagulant effect."
    },
    tuple(sorted(("paracetamol", "warfarin"))): {
        "severity": "minor",
        "description": "High doses of paracetamol may potentiate warfarin occasionally."
    },
    # Add more pairs as required
}

# For alternatives: group by drug class
CLASS_INDEX = {}
for k, v in DRUG_DB.items():
    CLASS_INDEX.setdefault(v["class"], []).append(k)

# -------------------------
# Data models
# -------------------------
class PatientInfo(BaseModel):
    age_years: Optional[int] = None
    weight_kg: Optional[float] = None
    allergies: Optional[List[str]] = Field(default_factory=list)

class ExtractedEntity(BaseModel):
    raw_text: str
    drug: Optional[str] = None
    dose: Optional[str] = None
    frequency: Optional[str] = None
    duration: Optional[str] = None

class NormalizedDrug(BaseModel):
    key: str  # key in DRUG_DB
    name: str
    id: str

class InteractionRecord(BaseModel):
    drug1: NormalizedDrug
    drug2: NormalizedDrug
    severity: str
    description: str

class DosageCheck(BaseModel):
    drug: NormalizedDrug
    detected_dose: Optional[str]
    suggested_dose: Optional[str]
    status: str  # "ok" / "warning" / "unknown"
    rationale: Optional[str]

class AnalyzeResponse(BaseModel):
    request_id: str
    timestamp: datetime
    extracted: List[ExtractedEntity]
    normalized: List[NormalizedDrug]
    interactions: List[InteractionRecord]
    dosage_checks: List[DosageCheck]
    alternatives: Dict[str, List[NormalizedDrug]]
    raw_text: Optional[str] = None

# -------------------------
# Utility & service functions
# -------------------------
def ocr_extract_text(image_bytes: bytes) -> str:
    """
    Basic OCR wrapper. Uses pytesseract if available; otherwise returns placeholder.
    TODO: replace with robust OCR (Google Vision) in production.
    """
    if pytesseract:
        try:
            img = Image.open(io.BytesIO(image_bytes))
            text = pytesseract.image_to_string(img)
            return text
        except Exception:
            return ""
    else:
        # Fallback – user should provide text; OCR not available in this environment
        return ""

# Very simple regex-based parser for prescription text lines.
_DRUG_LINE_RE = re.compile(
    r"(?P<drug>[A-Za-z][A-]()
