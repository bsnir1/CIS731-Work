# CIS 731 Custom Domain Ontology, Change Log, and Competency Questions

## 1. Derived Ontology (PS 6 Baseline)
Built specifically for the Vocadito predictive multimedia (VDB track) pipeline rather than reusing the instructor's trope ontology.

- **Classes (8):** `Corpus`, `Recording` (subclass of document), `Annotation`, `NoteEvent`, `Chunk`, `Embedding`, `ContourLabel`, `License`.
- **Granularity:** The `Chunk` (up to 12 consecutive notes, capped at 30.0 s) is the core analytical unit because the 37-dim vector, melodic-contour label, and FAISS `IndexIDMap2` entry all attach at the chunk level while tracing back to the source annotation CSV via `derivedFrom`.

| Relation | From -> To | Cardinality |
| :--- | :--- | :--- |
| `contains` | `Corpus -> Recording` | 1 to many; each `Recording` belongs to 1 `Corpus` |
| `hasLicense` | `Recording -> License` | Exactly 1 (`CC-BY-4.0` for Zenodo `5578807` v3) |
| `hasAnnotation` | `Recording -> Annotation` | 1 to 2 (`A1`, `A2`); each `Annotation` belongs to 1 `Recording` |
| `containsNote` | `Annotation -> NoteEvent` | 1 to many; each `NoteEvent` belongs to 1 `Annotation` |
| `derivedFrom` | `Chunk -> Annotation` | Exactly 1 |
| `covers` | `Chunk -> NoteEvent` | 1 to 12 consecutive notes; each `NoteEvent` is covered by 1 to 2 chunks (stride 6) or up to 4 chunks (stride 3 silver expansion) |
| `hasEmbedding` | `Chunk -> Embedding` | Exactly 1 (37-dim L2-normalized `pc12-int25-v1` float32 vector) |
| `hasLabel` | `Chunk -> ContourLabel` | Exactly 1 of 8 locked labels (`ascending`, `descending`, `arch`, `valley`, `undulating`, `static`, `mixed`, `undetermined`) |

## 2. Schema & Ontology Change Log (PS 6 -> HW 12)
- **v1.0 (MP 5 -> PS 6):** Extended `TranscriptChunk` into `vocadito_chunk.schema.json` (JSON Schema Draft 2020-12, `additionalProperties: false`) by adding `chunk_id`, `doc_id`, `annotator`, `offset_start_sec`, `offset_end_sec`, `n_notes` (1..12), `source_hash` (SHA-256), `license_class`, `corpus_type`, `release_year` (2021), `trope_ids`, `embedding_model`, `embedding_dim` (37), `vector`, and conditional `allOf` binding `n_notes <= 2` to `contour.undetermined`.
- **v1.1 (MP 9 Gold & Silver Expansion):** Added human-adjudicated ground truth (`source=gold`, `n=50` in `gold_adjudicated.jsonl`, audio-only codebook) and stride-3 weak-supervision silver pool (`source=silver`, `n=1,076` in `silver_pool_expanded.jsonl`) while keeping the 8-class `ContourLabel` vocabulary and 37-dim `Embedding` representation fixed.
- **v1.2 (MP 10 / PS 11 / HW 12 Contracts & Guardrails):** Enforced `grading_eligible=True` exclusively on `source=gold` (`grading_eligible=False` on `source=silver`), added out-of-fold temperature scaling (`T=0.318`), and enforced MIDI-integer input sanitization (`zero lyric reproduction`).

## 3. Competency Questions & Verified Answers
1. **Which chunks come from `CC-BY-4.0` recordings and carry the label `contour.arch`?**
   - *Result:* All 40 recordings carry `license_class="CC-BY-4.0"`. In the base stride-6 corpus (638 chunks), 87 `A1` chunks and 67 `A2` chunks (154 total) carry `contour.arch`; in the expanded stride-3 silver pool (1,076 chunks), 274 chunks carry `arch`, and in `gold_adjudicated.jsonl` (50 chunks), 6 chunks carry `arch`.
2. **For a given recording, which time-overlapping chunks do `A1` and `A2` label differently?**
   - *Result:* Querying by shared `(doc_id, window_start)` pairs across `hasAnnotation` (`A1` vs. `A2`) surfaces cross-annotator boundary disagreements—for example on `vocadito_1` (`w0006`–`w0048`), where `A1` and `A2` diverge due to subtle note-onset/pitch-segmentation differences, contributing to the accuracy gap between `A1` (`0.4483`, `n=29`) and `A2` (`0.2857`, `n=21`) on the gold set.
3. **Which embeddings in the index have no chunk from an admitted recording (orphans)?**
   - *Result:* **0 orphan embeddings.** The `vdb_upsert` `deal` contract enforces `doc_id in ADMITTED_DOCS` before indexing, and `ID_MAP` maintains a strict 1-to-1 bijection between `chunk_id` and FAISS `int64` IDs (`1,076` silver records, leak-free from the `50` gold items).
4. **Which chunks are partial tail windows (`n_notes < 12`), and which annotation does each come from?**
   - *Result:* Filtered via `n_notes < 12` and linked via `derivedFrom` to `(doc_id, annotator)`—for example, in `vocadito_1_notesA1.csv` (59 notes), window `w0048` has `n_notes=11`, and in `vocadito_2_notesA1.csv` (76 notes), window `w0066` has `n_notes=10`; any tail window with `n_notes <= 2` is deterministically assigned `contour.undetermined` by the schema's `allOf` rule.
