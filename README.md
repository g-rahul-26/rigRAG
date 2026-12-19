# 📜 RegRAG — Cited answers about RBI KYC rules

RegRAG answers questions about the **Reserve Bank of India's Know Your Customer (KYC) Directions**,
using Retrieval-Augmented Generation (RAG). **Every answer cites the exact Direction and paragraph.**
If the answer is not in the documents, it says *"not found"* instead of guessing.
It understands English, Hindi and Hinglish.

**▶ Live demo: [rigrag.streamlit.app](https://rigrag.streamlit.app/)** (free hosting: if the app was asleep, it wakes up in under a minute)

![RegRAG dark UI: an answer with an open citation card, and a friendly "not found" box for an off-topic question](docs/screenshot-dark.png)

**Corpus:** 10 RBI KYC Directions (Commercial Banks, Small Finance Banks, Payments Banks, Local Area Banks,
Regional Rural Banks, Urban and Rural Co-operative Banks, NBFCs, All India Financial Institutions,
Asset Reconstruction Companies), 1,992 indexed passages.
**Cost: ₹0.** Free LLM APIs (Groq, NVIDIA NIM, Gemini) or a local LLM (Ollama), plus local embedding and reranking models.

---

## How it works

```
INGESTION                                      QUESTION
PDFs → parse → paragraph-aware chunks          question → translate (Hindi/Hinglish) → add RBI terms (e.g. V-CIP)
     → metadata (circular no, date,                     → institution filter (NBFC, AIFI, payments bank …)
       supersession, institution type)                  → multi-query rewrites (+ HyDE)
     → embeddings → ChromaDB + BM25                     → hybrid search (vectors + BM25, rank fusion)
                                                        → cross-encoder rerank → merge duplicate paragraphs
                                                        → relevance check: retry, or refuse if nothing fits
                                                        → answer ONLY from the sources, with [S#] citations
```

Each **version** switches on one more technique, so the evaluation can show what each one adds:

| Version | Technique added |
|---|---|
| v0 | Dense vector search (baseline) |
| v1 | + Hybrid search (BM25 + vectors, Reciprocal Rank Fusion) |
| v2 | + Cross-encoder reranker |
| v3 | + Multi-query / RAG-Fusion |
| v4 | + HyDE (hypothetical document embedding) |
| v5 | + Routing (RBI vs SEBI) |
| v6 | + Corrective RAG (grade → retry → refuse) — **the version the app uses** |

---

## Results

Final evaluation, run `20261218_162801`:
- **Answer model:** `nvidia/nemotron-3.5-super-vl-120b-a12b` on NVIDIA NIM, with thinking off, used for every LLM step.
- **Judge:** `minimaxai/minimax-m3.1-flash`, a different model family, so the answer model never grades itself.
- **Test set:** 48 hand-reviewed questions, 42 answerable and 6 off-topic.

| Version | Hit@1 | Hit@5 | MRR | Recall@20 | Citation hit | Correct | Faithful | Refuses off-topic |
|---|---|---|---|---|---|---|---|---|
| v0 Dense only (baseline) | 95% | 95% | 0.95 | 98% | 95% | 80% (33/41)* | 100% | 6/6 |
| v3 + Multi-query | 95% | 95% | 0.95 | 100% | 100% | **90%** (38/42) | 95% | 6/6 |
| **v6 + CRAG (full)** | 95% | 95% | 0.95 | 100% | 98% | **90%** (38/42) | **100%** | 6/6 |

\* One v0 question (q003) timed out on NVIDIA and is excluded from v0's count.

**What the numbers show**
- **Multi-query is the technique that clearly helps:** Correct rises from 80% to 90%, and citation hit reaches 100%. The same pattern showed up in an earlier run with a different answer model (`openai/gpt-oss-120b`: 84% → 92%).
- **CRAG adds trust rather than accuracy:** v6 matches v3 on correctness and is the only version at 100% faithful. For regulatory answers, refusing is better than an unsupported claim.
- **All versions refuse all 6 off-topic questions** (interest rates, the repo rate, IPO lot sizes and so on).

**How to read these numbers honestly**
- **The test set is too easy to separate the versions on retrieval:** Hit@1 is a flat 95% for every version. Harder questions (multi-paragraph answers, more Hinglish) are planned.
- **Each question is worth about 2.4 percentage points**, so 80% vs 90% is a difference of four answers.
- **Speed is not reported** because many answers in an eval run come from the answer cache. Measure latency with `USE_LLM_CACHE=0`.
- **Correct and Faithful come from an LLM judge**, not human labels. The judge sees the full source text and which Direction each source comes from.

---

## Known limitations

These are the questions the full pipeline (v6) still gets wrong, with the cause traced for each:

| ID | Question | What goes wrong | Cause |
|---|---|---|---|
| **q031** | Can an AIFI use video-based customer identification for updating or periodically refreshing a customer's KYC? | Refuses ("not found") | **Wording gap plus the reranker** (details below) |
| **m05** | Bank account kholne ke liye kaun se documents chahiye? | Lists documents for companies and societies, not for an individual | The query "documents to open a bank account" matches the entity document lists; the paragraph for individuals (OVD / Aadhaar, PAN or Form 60) is never retrieved |
| **q015** | What risk management and CDD programme must an NBFC have? | Correct but incomplete | Long list answers drop items: it misses "based on ML/TF risks and size of business" and "monitor and enhance controls" |
| **f04** | How long must banks keep KYC records after an account is closed? | Says "five years" but mixes in the separate DARPAN rule for non-profits and drops "whichever is later" | Several near-identical record-keeping paragraphs; this run's model blended them. The same question was answered correctly in the live test (see below) |

**The q031 investigation, in short.** The answer is AIFI Para 26: *"The AIFI may undertake V-CIP to carry out … (3) Updation / Periodic updation of KYC"*. The question uses everyday words ("video-based identification", "refreshing") while the RBI text uses "V-CIP" and "updation".

1. **Institution filter:** restricting the search to the AIFI Direction didn't help. All retrieved passages were already from the AIFI Direction.
2. **Reverse glossary:** adding the RBI terms (V-CIP, periodic updation) to the question and to the multi-query rewrites moved Para 26 from **32nd to 9th** in search. This fix is kept.
3. **The reranker then demotes it:** the MiniLM cross-encoder puts Para 26 **17th of 20**, because the answering clause is the last line of a paragraph that is mostly about onboarding. Only the top 5 reach the LLM.
4. **A stronger reranker** (`BAAI/bge-reranker-base`) moved it to **8th**, still outside the top 5. It was about 6× slower on CPU and made no measurable difference on any other question, so it was not adopted.
5. **Blending the reranker with the search rank** (9 rank-fusion variants) gets it no higher than 14th, because Para 26 is only 9th even before reranking.

**Lesson:** the remaining failures are vocabulary gaps between users and regulators, not model problems. A synonym list per failure does not scale; a larger, harder test set and passage-level splitting of long paragraphs are the better next steps.

Other limits:
- **Scope:** only the KYC Directions. Loans, deposits, interest rates and SEBI rules are refused.
- **Model-dependent wording:** results vary slightly between answer models. For example, f05 ("a customer refuses to give KYC documents") was wrongly refused in the live test but answered correctly in the final run.
- **Free tiers:** providers rate-limit; the app then shows a friendly "busy, try again" message.
- **Model retirements:** free providers retire models without warning; NVIDIA retired Mistral Large and Gemma 4 during this project. Model names are therefore settings, not code.

---

## Live examples

Six questions that were **not** in the test set, asked live to the full pipeline on 18 Dec 2026 and checked by hand against the cited paragraphs:

| # | Question | Result | Cited source |
|---|---|---|---|
| 1 | What is a small account and what limits apply to it? | ✅ ₹1 lakh credits per year, ₹10,000 withdrawals per month, ₹50,000 maximum balance; valid 12 months, extendable by 12 | Small Finance Banks Para 29 |
| 2 | Can I open a bank account with Form 60 if I don't have a PAN? | ✅ Yes, "Form 60 shall be obtained from persons who do not have PAN" | Payments Banks Para 76 |
| 3 | Video call se KYC karwa sakte hain kya? *(Hinglish)* | ✅ Yes, V-CIP is allowed and treated on par with face-to-face identification; answered in Hinglish | AIFI Para 5, ARC Para 26 |
| 4 | How long must banks keep KYC records after an account is closed? | ✅ Five years after the relationship ends or the account is closed, whichever is later | Small Finance Banks Para 52 |
| 5 | What should a bank do if a customer refuses to give KYC documents? | ❌ Wrongly refused: the answer ("non-cooperation of the customer", Para 16) exists but uses different words | — |
| 6 | What is the interest rate on a fixed deposit? | ✅ Correctly refused (off-topic) | — |

**5 of 6 correct.** These six questions were then added to the test set as f01–f05 and n06.

---

## Production path

The demo runs on free APIs. For real use in a bank or a compliance team:

- **Managed model gateway (e.g. Amazon Bedrock):**
  - Call the answer model through your organisation's cloud account instead of shared free-tier API keys.
  - That gives access control through your own identity and permission system, private networking, quotas you control, central logging and content guardrails.
  - In code, it means adding one more provider to `generation/llm.py`, next to Groq, NVIDIA and Gemini; the provider order is already a setting.
  - Re-run the evaluation with the chosen model before switching.
- **Offline / air-gapped (Ollama):**
  - The embedding model and reranker already run locally, and `LLM_PROVIDERS=ollama` uses a local LLM, so nothing leaves the machine.
  - Smaller local models are weaker, so re-run the evals and compare before relying on it.
- **Keeping the content current:** re-ingest when RBI updates a Direction. The ingest step already detects "in supersession of…" links and warns when a cited circular has been replaced.
- **Monitoring:** log questions that end in "not found" and review them regularly. They show exactly where the vocabulary gaps are, and they make good new test questions.
- **Quality gate:** keep the eval suite (`evals/`) in CI, add human labels (`evals/human_labels.py`) to check the LLM judge, and grow the test set with harder questions.

---

## Run it yourself

**You need:** Python 3.10–3.12 (tested on 3.12), about 3 GB of free disk space and 8 GB RAM.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate      Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

**LLM keys** (free; at least one). Copy `.env.example` to `.env` and paste your keys:
- **Groq:** https://console.groq.com/keys
- **NVIDIA NIM:** https://build.nvidia.com
- **Gemini:** https://aistudio.google.com/apikey
- **Ollama** (offline, no key): https://ollama.com

`LLM_PROVIDERS` sets the fallback order, for example `groq,nvidia,gemini`. With NVIDIA reasoning models, `NVIDIA_THINKING=off` is about 4× faster.

```bash
pytest -q                                   # offline tests, no keys needed (40 tests)
python -m ingest.build_index                # build the index from PDFs in data/raw/rbi
streamlit run app/streamlit_app.py          # web app
python ask.py "Who is a Politically Exposed Person?" --debug   # terminal
```

The 10 KYC Directions (public RBI documents) are included in `data/raw/rbi/`. To fetch newer versions, run `python -m ingest.scraper --source rbi --keyword KYC --limit 20`.

**Evaluate**
```bash
python -m evals.run_evals --versions v0 v3 v6                 # answers + LLM judge, saved per question
python -m evals.run_evals --versions v0 v1 v2 --retrieval-only  # cheap, no LLM needed
python -m evals.rejudge --runs evals/results/<stamp>_v6.jsonl  # re-score old runs (resumable)
```
Set `LLM_PROVIDERS=nvidia` (or another single provider) **for the whole run**. With a fallback chain, a busy provider silently swaps in a different model and the results become a mix of two models.

**Deploy to Streamlit Community Cloud (free)**
1. On share.streamlit.io, create an app from this GitHub repo: branch `main`, main file `app/streamlit_app.py`, Python 3.12 (under Advanced settings).
2. Paste the keys into **Advanced settings → Secrets** (TOML format, every value in quotes), for example `GROQ_API_KEY = "..."` and `LLM_PROVIDERS = "groq,nvidia,gemini"`. Streamlit exposes them as environment variables, which `config.py` reads.
3. Streamlit Cloud installs `app/requirements.txt` (CPU-only torch). On first start the app builds its index from the PDFs in `data/raw/rbi/`, which takes a few minutes. Later visits reuse it until the app restarts.

API keys never go in the repo: `.env` is git-ignored.

**Deploy to Hugging Face Spaces (needs a paid plan for Python Spaces)**
```bash
python -m deploy.prepare_space     # builds a clean bundle in ../hf_space (code, CPU requirements, prebuilt index)
```
The bundle never contains `.env` or API keys; the script stops if it finds one. Put the keys in the Space's **Settings → Variables and secrets**.

---

## Project structure
```
config.py              all settings (read from .env or environment variables)
pipeline.py            RegRAG class, versions v0-v6, institution filter
ask.py                 command-line Q&A
app/streamlit_app.py   web UI (dark theme in .streamlit/config.toml); app/requirements.txt for Streamlit Cloud
ingest/                scraper, PDF parser, paragraph-aware chunker, metadata, build_index
retrieval/             ChromaDB + BM25 store, rank fusion, reranker, query rewriting + RBI-term glossary,
                       RBI/SEBI router, institution tagging, duplicate merging, CRAG grading
generation/            LLM client (Groq / NVIDIA / Gemini / Ollama fallback, retries, cache), prompts, citations
evals/                 test set (48 questions), run_evals, rejudge, LLM judge, metrics, human labels
deploy/                Hugging Face Space bundle builder + CPU requirements
tests/                 offline tests (synthetic PDFs, fake LLM)
```

## Troubleshooting
| Problem | Fix |
|---|---|
| `No LLM provider configured` | Add a key to `.env` (locally) or to the app's Secrets (Streamlit Cloud / Hugging Face) |
| "The free AI services … are busy" | Rate limit reached on every provider; wait a minute or add another provider |
| `Error code: 410` (Gone) | The provider retired that model; pick a current one and set it in `.env` |
| `Index was built with X but EMBED_MODEL is Y` | Re-run `python -m ingest.build_index` |
| A PDF is skipped as "scanned" | It is an image-only PDF; OCR is not included |

*Disclaimer: an educational project, not legal advice. Always check the official RBI Direction before acting.*
