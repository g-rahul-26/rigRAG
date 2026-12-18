"""Many RBI Directions repeat the SAME paragraph (Commercial Banks, NBFCs, Payments Banks ... KYC Directions).
Showing 5 copies of one rule wastes all the context slots. We keep the best-ranked copy and remember
where else it appears ("Same rule also in: ...")."""
from __future__ import annotations

import re


def _shingles(text: str, n: int = 5) -> set[str]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    return {" ".join(words[i: i + n]) for i in range(max(1, len(words) - n + 1))}


def similarity(a: str, b: str) -> float:
    sa, sb = _shingles(a), _shingles(b)
    return len(sa & sb) / len(sa | sb) if sa and sb else 0.0


def dedupe(chunks: list[dict], threshold: float = 0.75, prefer=None) -> list[dict]:
    """prefer(chunk) -> bool: when a later near-identical copy is preferred and the kept one isn't
    (e.g. the question says 'bank' and the kept copy is from the NBFC Direction), the preferred copy takes
    the kept copy's place in the ranking. The other copy is still listed in also_in."""
    kept: list[dict] = []
    for c in chunks:
        idx = next((i for i, k in enumerate(kept) if similarity(k["text"], c["text"]) >= threshold), None)
        if idx is None:
            kept.append({**c, "also_in": [], "also_in_ids": []})
            continue
        dup_of = kept[idx]
        if c["doc_id"] == dup_of["doc_id"]:
            continue
        if prefer is not None and prefer(c) and not prefer(dup_of):
            also = [(t, d) for t, d in zip(dup_of["also_in"], dup_of["also_in_ids"]) if d != c["doc_id"]]
            also.insert(0, (dup_of["title"], dup_of["doc_id"]))
            kept[idx] = {**c, "score": dup_of.get("score", c.get("score")),
                         "also_in": [t for t, _ in also], "also_in_ids": [d for _, d in also]}
        elif c["title"] not in dup_of["also_in"]:
            dup_of["also_in"].append(c["title"])
            dup_of["also_in_ids"].append(c["doc_id"])
    return kept
