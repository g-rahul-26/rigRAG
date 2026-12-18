"""Institution filter (Phase 6).

Each RBI KYC Direction applies to ONE institution type (Commercial Banks, NBFCs, AIFIs, ...), so every chunk is
tagged with the institution types of its Direction (from the title). If a question names an institution type,
retrieval is restricted to the matching Directions; if it only says "bank", bank Directions are preferred when
near-identical copies of a paragraph are merged.
"""
from __future__ import annotations

import re

# key -> (label, regex on the Direction TITLE, regex on the QUESTION, is it a bank?)
INSTITUTIONS: dict[str, tuple[str, str, str, bool]] = {
    "commercial_bank": ("Commercial Banks", r"\bcommercial banks?\b",
                        r"\b(scheduled )?commercial banks?\b|\bscbs?\b", True),
    "payments_bank": ("Payments Banks", r"\bpayments banks?\b", r"\bpayments? banks?\b", True),
    "small_finance_bank": ("Small Finance Banks", r"\bsmall finance banks?\b",
                           r"\bsmall finance banks?\b|\bsfbs?\b", True),
    "local_area_bank": ("Local Area Banks", r"\blocal area banks?\b", r"\blocal area banks?\b", True),
    "regional_rural_bank": ("Regional Rural Banks", r"\bregional rural banks?\b",
                            r"\bregional rural banks?\b|\brrbs?\b", True),
    "rural_coop_bank": ("Rural Co-operative Banks", r"\brural co-?operative banks?\b",
                        r"\brural co-?operative banks?\b|\bstate co-?operative banks?\b|"
                        r"\bdistrict central co-?operative banks?\b|\bstcbs?\b|\bdccbs?\b", True),
    "urban_coop_bank": ("Urban Co-operative Banks", r"\burban co-?operative banks?\b",
                        r"\burban co-?operative banks?\b|\bucbs?\b", True),
    "nbfc": ("Non-Banking Financial Companies", r"\bnon-banking financial compan(y|ies)\b",
             r"\bnbfcs?\b|\bnon-?banking financial compan(y|ies)\b", False),
    "aifi": ("All India Financial Institutions", r"\ball india financial institutions?\b",
             r"\baifis?\b|\ball india financial institutions?\b", False),
    "arc": ("Asset Reconstruction Companies", r"\basset reconstruction compan(y|ies)\b",
            r"\barcs?\b|\basset reconstruction compan(y|ies)\b", False),
}
BANK_TYPES = {k for k, v in INSTITUTIONS.items() if v[3]}
# "co-operative bank" without urban/rural means both co-operative Directions
COOP_ANY = r"\bco-?operative banks?\b"
GENERIC_BANK = r"\bbanks?\b|\bbanking\b"


def institutions_for_title(title: str) -> list[str]:
    """Tags for a chunk, from its Direction title: the specific type(s) plus the group 'bank' for bank types."""
    t = (title or "").lower()
    tags = [k for k, (_, title_re, _, _) in INSTITUTIONS.items() if re.search(title_re, t)]
    if any(k in BANK_TYPES for k in tags):
        tags.append("bank")
    return tags


def chunk_institutions(chunk: dict) -> list[str]:
    """Stored tags if the index was built with them, else derived from the title (older indexes)."""
    tags = chunk.get("institutions")
    return list(tags) if tags is not None else institutions_for_title(chunk.get("title", ""))


def detect_institutions(question: str) -> set[str]:
    """Specific institution types named in the question (e.g. {'aifi'}). Empty if none is named."""
    q = (question or "").lower()
    found = {k for k, (_, _, q_re, _) in INSTITUTIONS.items() if re.search(q_re, q)}
    if not found & {"rural_coop_bank", "urban_coop_bank"} and re.search(COOP_ANY, q):
        found |= {"rural_coop_bank", "urban_coop_bank"}
    return found


def mentions_bank_generically(question: str) -> bool:
    """'bank' is mentioned but no specific institution type - used for the soft boost only."""
    return bool(re.search(GENERIC_BANK, (question or "").lower())) and not detect_institutions(question)


def labels(keys) -> list[str]:
    return [INSTITUTIONS[k][0] for k in sorted(keys) if k in INSTITUTIONS]
