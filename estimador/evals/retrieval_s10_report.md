## Retrieval evaluation — precision@5, MRR and latency

Golden set: 5 queries · 5 timed runs per query/config · recall_k=50 · RRF k=60 · reranker=cross-encoder/mmarco-mMiniLMv2-L12-H384-v1

| Config | Search | Reranking | Precision@5 | Δ vs A | MRR | Latency mean (ms) | Latency p95 (ms) | Latency × A |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A | Vector | No | 0.92 | +0.00 | 1.00 | 53.0 | 58.2 | 1.0× |
| B | Hybrid | No | 0.92 | +0.00 | 1.00 | 57.8 | 72.1 | 1.1× |
| C | Vector | Yes | 0.92 | +0.00 | 1.00 | 5253.7 | 6663.3 | 99.2× |
| D | Hybrid | Yes | 0.92 | +0.00 | 1.00 | 6209.1 | 8843.7 | 117.2× |

### Per-query precision@5

| Query | A | B | C | D |
| --- | --- | --- | --- | --- |
| Q1 | 1.00 | 1.00 | 0.80 | 0.80 |
| Q2 | 1.00 | 1.00 | 1.00 | 1.00 |
| Q3 | 0.80 | 0.80 | 0.80 | 0.80 |
| Q4 | 0.80 | 0.80 | 1.00 | 1.00 |
| Q5 | 1.00 | 1.00 | 1.00 | 1.00 |

### Top-5 budgets retrieved (relevant marked with *)

**Q1** — Mobile banking application with OAuth2 authentication, PSD2 open banking compliance, strong customer authentication and a transaction ledger.

- A: BUD-2024-001*, BUD-2024-001*, BUD-2024-001*, BUD-2024-001*, BUD-2024-003*
- B: BUD-2024-001*, BUD-2024-001*, BUD-2024-001*, BUD-2024-001*, BUD-2024-003*
- C: BUD-2024-001*, BUD-2024-001*, BUD-2024-001*, BUD-2024-001*, BUD-2024-016
- D: BUD-2024-001*, BUD-2024-001*, BUD-2024-001*, BUD-2024-001*, BUD-2024-016

**Q2** — Headless e-commerce storefront with a product catalog, shopping cart checkout and personalized product recommendations.

- A: BUD-2024-005*, BUD-2024-005*, BUD-2024-005*, BUD-2024-005*, BUD-2024-017*
- B: BUD-2024-005*, BUD-2024-005*, BUD-2024-005*, BUD-2024-005*, BUD-2024-017*
- C: BUD-2024-005*, BUD-2024-005*, BUD-2024-005*, BUD-2024-005*, BUD-2024-017*
- D: BUD-2024-005*, BUD-2024-005*, BUD-2024-005*, BUD-2024-005*, BUD-2024-017*

**Q3** — Telemedicine platform for patient appointment scheduling and video consultations with HL7/FHIR integration and clinical records.

- A: BUD-2024-009*, BUD-2024-009*, BUD-2024-009*, BUD-2024-009*, BUD-2024-012
- B: BUD-2024-009*, BUD-2024-009*, BUD-2024-009*, BUD-2024-009*, BUD-2024-012
- C: BUD-2024-009*, BUD-2024-009*, BUD-2024-009*, BUD-2024-009*, BUD-2024-012
- D: BUD-2024-009*, BUD-2024-009*, BUD-2024-009*, BUD-2024-009*, BUD-2024-012

**Q4** — Industrial IoT platform ingesting sensor telemetry for predictive maintenance and real-time equipment monitoring in a factory.

- A: BUD-2024-013*, BUD-2024-013*, BUD-2024-013*, BUD-2024-015*, BUD-2024-014
- B: BUD-2024-013*, BUD-2024-013*, BUD-2024-013*, BUD-2024-015*, BUD-2024-014
- C: BUD-2024-013*, BUD-2024-013*, BUD-2024-013*, BUD-2024-015*, BUD-2024-015*
- D: BUD-2024-013*, BUD-2024-013*, BUD-2024-013*, BUD-2024-015*, BUD-2024-015*

**Q5** — Real-time payments gateway with fraud detection, transaction reconciliation and a double-entry ledger.

- A: BUD-2024-003*, BUD-2024-003*, BUD-2024-003*, BUD-2024-003*, BUD-2024-001*
- B: BUD-2024-003*, BUD-2024-003*, BUD-2024-003*, BUD-2024-003*, BUD-2024-001*
- C: BUD-2024-003*, BUD-2024-003*, BUD-2024-003*, BUD-2024-003*, BUD-2024-001*
- D: BUD-2024-003*, BUD-2024-003*, BUD-2024-003*, BUD-2024-003*, BUD-2024-001*

