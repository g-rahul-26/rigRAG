from retrieval.dedupe import dedupe
from retrieval.query_transform import expand_acronyms
from retrieval.institution import (chunk_institutions, detect_institutions, institutions_for_title,
                                   mentions_bank_generically)

PB = "Reserve Bank of India (Payments Banks – Know Your Customer) Directions, 2025"
NBFC = "Reserve Bank of India (Non-Banking Financial Companies – Know Your Customer) Directions, 2025"
AIFI = "Reserve Bank of India (All India Financial Institutions – Know Your Customer) Directions, 2025"
UCB = "Reserve Bank of India (Urban Co-operative Banks – Know Your Customer) Directions, 2025"


def test_tags_from_direction_title():
    assert institutions_for_title(PB) == ["payments_bank", "bank"]
    assert institutions_for_title(NBFC) == ["nbfc"]
    assert institutions_for_title(AIFI) == ["aifi"]
    assert institutions_for_title("Widget Account Directions") == []  # unknown -> no tags, never filtered


def test_chunk_tags_fall_back_to_title():
    assert chunk_institutions({"title": UCB}) == ["urban_coop_bank", "bank"]
    assert chunk_institutions({"title": UCB, "institutions": ["x"]}) == ["x"]


def test_detect_institution_in_question():
    assert detect_institutions("Can an AIFI use V-CIP for periodic updation?") == {"aifi"}
    assert detect_institutions("Do I need Aadhaar for KYC with a payments bank?") == {"payments_bank"}
    assert detect_institutions("What must an NBFC do?") == {"nbfc"}
    assert detect_institutions("KYC rules for a co-operative bank") == {"rural_coop_bank", "urban_coop_bank"}
    assert detect_institutions("What is Digital KYC?") == set()
    assert detect_institutions("Bank account kholne ke liye kaun se documents chahiye?") == set()


def test_generic_bank_is_boost_only():
    assert mentions_bank_generically("Can a bank tell a customer why they are high risk?")
    assert not mentions_bank_generically("What must a payments bank do?")
    assert not mentions_bank_generically("What is Digital KYC?")


def test_reverse_glossary_adds_regulatory_terms():
    q = "Can an AIFI use video-based customer identification for updating or periodically refreshing a customer's KYC?"
    out = expand_acronyms(q)
    assert "V-CIP" in out and "periodic updation" in out
    assert "V-CIP" in expand_acronyms("Is video KYC allowed?")
    assert "updation" in expand_acronyms("How often must I update my KYC?")
    # already in RBI wording -> nothing added twice
    assert expand_acronyms("What is V-CIP?").count("V-CIP") == 1
    assert "updation / periodic" not in expand_acronyms("What is the periodicity of KYC updation?")
    assert expand_acronyms("What is the rule?") == "What is the rule?"


def test_dedupe_prefers_bank_copy():
    text = "Regulated entities shall carry out periodic updation of KYC at least once in every two years."
    chunks = [{"doc_id": "n", "title": NBFC, "text": text, "score": 0.9},
              {"doc_id": "p", "title": PB, "text": text + " ", "score": 0.8}]
    out = dedupe(chunks, prefer=lambda c: "bank" in chunk_institutions(c))
    assert [c["doc_id"] for c in out] == ["p"]          # bank copy kept...
    assert out[0]["also_in_ids"] == ["n"]               # ...NBFC copy still remembered
    assert out[0]["score"] == 0.9                       # keeps the best copy's rank
    assert [c["doc_id"] for c in dedupe(chunks)] == ["n"]  # no preference -> unchanged behaviour
