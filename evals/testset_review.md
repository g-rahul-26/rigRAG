# Test set review (Phase 4, steps 2-3)

Draft: `evals/testset.draft.jsonl` (40 questions). Final: `evals/testset.jsonl` (42 items).

| | Count |
|---|---|
| Kept unchanged | 1 |
| Fixed | 30 |
| Deleted | 9 |
| Manual added (m01-m06, n01-n05) | 11 |
| **Final total** | **42** |

`expected_doc = "Know Your Customer"` with blank `expected_para` is used wherever the question does not name an institution and the same rule appears in several KYC Directions (paragraph numbers differ between Directions).

## Deleted questions

| ID | Question | Reason |
|---|---|---|
| q012 | How do I send a request to the Central Designated Nodal Officer for UAPA? | Near-duplicate of q009 (same UAPA request procedure, Para 10.3) |
| q021 | What does the CNO do if verification shows assets belong to designated individuals or entities? | Near-duplicate of q019 (same CNO freeze-order step, Para 3.3) |
| q022 | Do we have to identify and verify the shareholders or beneficial owners of a company that is listed on an Indian stock exchange when opening an ARC account? | Near-duplicate of q005 (listed-company beneficial-owner exemption) |
| q023 | If a designated person tries to do a transaction with our bank, what steps must we take? | Near-duplicate of q011; also wrong premise - the rule is about dealers/DNFBPs, not 'our bank' |
| q026 | Do we have to identify and verify the shareholders or beneficial owners when opening an account for a company that's listed on an Indian stock exchange? | Near-duplicate of q005 (listed-company beneficial-owner exemption) |
| q032 | If a bank or other regulated entity receives a notice that someone's funds have been frozen by mistake, how soon must they report it to the central nodal officer? | Near-duplicate of q024 (inadvertent freeze reported within two working days, Para 11.2) |
| q011 | If a designated person asks for a transaction, what actions must the dealer take? | User decision after review: dealer/DNFBP rule from the annexed Section 12A order, not a bank KYC obligation |
| q028 | Who is the Central Nodal Officer for Section 12A and how can they be reached? | User decision after review: contact-details question (close to addresses boilerplate) |
| q030 | What Indian laws require banks to follow customer identification procedures for anti‑money‑laundering? | User decision after review: comes from the Introduction / preamble (boilerplate) |

## Fixed questions

| ID | What changed | Old expected_doc / para | New question |
|---|---|---|---|
| q001 | generic doc (rule in all 10 Directions); answer shortened; question reworded to not say 'we' | rbi_5b181f896e / 20 | Can a bank tell a customer why they were classified as high-risk? |
| q002 | generic doc (OVD definition shared by the Directions); dropped the Aadhaar proviso from the answer | rbi_f5e39671ff / 3 | Which documents count as an Officially Valid Document (OVD) for KYC? |
| q003 | generic doc (in 7 bank Directions); answer shortened | rbi_fb0b0adffe / 42 | How many advance notices does a bank have to send before the KYC update deadline, and does one of them need to be a letter? |
| q004 | generic doc (in 7 bank Directions); answer shortened to the core rule | rbi_87f0dd6857 / 41 | If I only need to change my address with the bank, what does the bank do and how long does it have to verify it? |
| q005 | generic doc (in all 10 Directions); answer made self-contained | rbi_921f72b2ea / 38 | When opening an account for a company listed on an Indian stock exchange, do we have to identify and verify its shareholders or beneficial owners? |
| q006 | answer shortened; kept Payments Banks doc because the question names a payments bank | rbi_a43d73ffca / 23 | Do I have to provide my Aadhaar number for KYC with a payments bank? |
| q007 | generic doc (in 9 Directions) | rbi_5ee8ec2fb5 / 15 | Can a bank open an account using a fake or anonymous name? |
| q008 | answer was truncated ('...') - completed from source; generic doc; question names Section 12A for context | rbi_5b1987295b / 8 | Under Section 12A of the WMD Act, who sends the details of frozen assets and of people prevented from entering India to the Ministry of External Affairs for the UN? |
| q009 | generic doc (in all 10 Directions); answer tightened | rbi_818d54f9bd / 10.3 | How do I send a request to the Central Designated Nodal Officer for UAPA, and what does the officer do with it? |
| q010 | generic doc; question made less vague; answer shortened | rbi_7bca9d7e86 / 8 | What should a bank's KYC/AML policy framework aim to achieve? |
| q013 | made generic (definition is shared; para '1' was a chunker artefact from a footnote); answer shortened | rbi_fb0b0adffe / 1 | What is 'Digital KYC'? |
| q014 | generic doc; para '1' was a chunker artefact; answer shortened | rbi_87f0dd6857 / 1 | How can I get my KYC Identifier? |
| q015 | removed odd '2025 requirements' wording; answer shortened; kept NBFC doc (question names NBFC) | rbi_921f72b2ea / 11 | What risk management and customer due diligence programme must an NBFC have under the KYC Directions? |
| q016 | generic doc (in all 10 Directions); answer shortened | rbi_a43d73ffca / 36 | What documents must a bank collect to open an account for an unincorporated association or a body of individuals? |
| q017 | generic doc (in 8 bank Directions); answer shortened | rbi_5ee8ec2fb5 / 40 | How frequently does a bank have to review the risk categorisation of its customers' accounts? |
| q018 | question was vague ('the verification results') - made specific; generic doc | rbi_5b1987295b / 6.3 | How soon must the State Police verification of immovable property of a designated individual be conveyed to the Central Nodal Officer for UAPA, and how? |
| q019 | generic doc; question names Section 12A for context; answer tightened | rbi_818d54f9bd / 3.3 | Under Section 12A, what does the CNO do if verification shows that assets belong to designated individuals or entities? |
| q020 | number fixed to source wording ('10 percent or more', not 'ten-percent or greater'); generic doc | rbi_7bca9d7e86 / 4 | What details does a bank need to collect to identify the beneficial owners of a trust? |
| q024 | answer was only a fragment - made a full sentence; question clarified; generic doc | rbi_87f0dd6857 / 11.2 | If a bank receives an application saying funds were frozen by mistake, how soon must it inform the Central Nodal Officer for UAPA? |
| q025 | answer starts with the direct yes; generic doc | rbi_921f72b2ea / 4.4 | Do regulators have to send the designated persons list to real estate agents and precious metal dealers right away? |
| q027 | generic doc | rbi_5ee8ec2fb5 / 3.4 | Who is responsible for appointing the UAPA Nodal Officer in each state or UT, and what rank should they hold? |
| q029 | generic doc; answer now states yes and the bank's ultimate responsibility | rbi_818d54f9bd / 47 | Can the bank rely on the KYC checks done by a professional intermediary when opening a client account? |
| q033 | generic doc (in all 10 Directions); question names Section 12A; answer shortened | rbi_fb0b0adffe / 57 | If a customer applies to unfreeze funds frozen under Section 12A, how soon must the bank forward the request to the CNO? |
| q034 | generic doc (in 8 Directions); answer starts with the direct no | rbi_87f0dd6857 / 46 | When opening a savings account for a Self Help Group, does the bank have to do customer due diligence on every member? |
| q035 | generic doc (in 9 Directions; not in ARC Directions); question reworded to say 'for a bank' | rbi_921f72b2ea / 25 | For a bank, what is the maximum total balance allowed in deposit accounts opened with Aadhaar OTP based e-KYC? |
| q036 | generic doc (in all 10 Directions); answer shortened | rbi_a43d73ffca / 37 | What documents does a bank need to verify when opening an account for a society, university or village panchayat? |
| q037 | generic doc; expected_para was 59 but the rule is Para 60 (now blank anyway); answer shortened | rbi_5ee8ec2fb5 / 59 | What extra steps must the bank take when dealing with customers or transactions from countries that don’t follow FATF recommendations? |
| q038 | generic doc; answer starts with the direct no | rbi_5b1987295b / 12 | Can a bank appoint its Principal Officer as the Designated Director? |
| q039 | generic doc; answer shortened | rbi_818d54f9bd / 13 | What actions does a bank need to take to make sure its KYC policy is being followed? |
| q040 | generic doc; answer shortened | rbi_7bca9d7e86 / 71 | What does the RBI require banks to do before launching new products or using new technologies to manage money‑laundering and terrorist‑financing risks? |

## Manual questions

- m01, m02, m03, m04, m06: verified against the source text, unchanged.
- m05: expected answer filled from Para 23 (CDD for individuals): For an individual: proof of possession of Aadhaar number or any OVD (or equivalent e-document) with identity and address details (or the KYC Identifier with consent to download from CKYCR), plus PAN or Form No. 60, and any other documents the bank may require.

## Previously unsure - decisions applied

- **q002**: Resolved - kept as is. (OVD definition matched word-for-word in 5 of 10 Directions; others likely differ only by line breaks.)
- **q011, q028, q030**: Resolved - deleted by user decision.
- **q035**: Resolved - question reworded to say 'for a bank' (the ARC Directions have no such limit).
- **q006 / q015 / q031**: Resolved - kept institution-specific (Payments Banks / NBFC / AIFI).
- **m05**: Resolved - kept as is (answer follows Para 23; small-account photograph procedure not included).

## Addition 2026-12-18: 6 fresh questions

Asked live to the v6 pipeline before being added, so they were never used for tuning. Expected answers are taken from the cited source text (Small Finance Banks Para 29, Payments Banks Para 76, AIFI Para 5 / ARC Para 26, Small Finance Banks Para 52, Para 16 "non-cooperation of the customer").

| ID | Question | Live result before adding |
|---|---|---|
| f01 | What is a small account and what limits apply to it? | correct |
| f02 | Can I open a bank account with Form 60 if I don't have a PAN? | correct |
| f03 | Video call se KYC karwa sakte hain kya? | correct (Hinglish) |
| f04 | How long must banks keep KYC records after an account is closed? | correct |
| f05 | What should a bank do if a customer refuses to give KYC documents? | wrongly refused ("refuses" vs "non-cooperation") |
| n06 | What is the interest rate on a fixed deposit? | correctly refused |

Test set is now 48 items: 42 factual + 6 not_in_corpus.
