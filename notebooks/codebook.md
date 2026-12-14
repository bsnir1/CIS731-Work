# Vocadito Melodic-Contour Annotation Codebook (MP 9 / HW 12)

## 1. Annotation Protocol
- **Modality:** Audio-only listening within each chunk's `[ts_start, ts_end]` window; MIDI pitch integers are hidden during labeling to prevent circularity with the geometric silver heuristics.
- **Scope:** 50 human-labeled gold chunks (`source=gold`), plus a 20-item blind intra-annotator (test-retest) overlap (`overlap_ids.txt`) after a multi-hour washout break.
- **Label Space (8 Locked Classes):** `ascending`, `descending`, `arch`, `valley`, `undulating`, `static`, `mixed`, `undetermined`.

## 2. Perceptual Decision Rules
- **ascending:** General ascending line.
- **descending:** General descending line.
- **arch:** Upside-down U shape with a high peak.
- **valley:** U shape with a low floor.
- **undulating:** Note hovers around a center in a sine or cosine waveform.
- **static:** Little to no motion; stays around the same note.
- **mixed:** Mixture of contour forms or no easy form to tie to.
- **undetermined:** Too much interference or cannot be categorized confidently.

## 3. Tie-Breaking Precedence
When a vocal phrase exhibits competing cues (e.g., vocal vibrato, brief opening dips, or a final-note drop), apply this precedence order:

`undetermined > static > global arch / valley > undulating > net ascending / descending > mixed`

## 4. Documented Boundary Examples (Adjudicated Gold)
| `item_id` | Window (`ts_start`–`ts_end`) | Effort (sec) | Final Label | Boundary Rationale |
| :--- | :--- | :---: | :--- | :--- |
| `vocadito_3:A2:w0030` | 13.22s–18.04s | 30 | `undulating` | Dips before rising, but opening rise and mid-phrase hover create repeated direction changes rather than a single `valley`. |
| `vocadito_23:A1:w0000` | 1.49s–4.85s | 50 | `undulating` | Hovers around a central pitch with two dips; dominant oscillating body overrides the lower ending (`descending` / `mixed`). |
| `vocadito_33:A2:w0072` | 24.50s–27.87s | 110 | `ascending` | Brief initial dip followed by a clear upward leap and high plateau; global upward trajectory overrides `mixed`. |
