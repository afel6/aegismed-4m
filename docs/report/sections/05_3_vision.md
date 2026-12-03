# Section 5.3 — Vision

<!-- Owner: M4. Outline: "Report section outline" in docs/tasks/M4.md. Every measured number comes from a file in eval/results/; none is typed by hand. -->

The lab-report parser (`src/vision/vision_parser.py`) reads one scanned lab report, a PNG or JPEG image, into a
validated `LabExtractionResult`: the patient id, the report date, and five biomarkers (Hemoglobin, WBC, Glucose,
Creatinine, HbA1c), each flagged LOW, NORMAL or HIGH. This section measures its two reading methods on 10 lab
reports whose correct values are known. Every measured number here comes from
[`eval/results/vision_accuracy.json`](../../../eval/results/vision_accuracy.json).

## 5.3.1 Setup

**Test images.** `scripts/make_lab_images.py` draws the 10 reports with Pillow and writes their correct values to
`eval/data/lab_reports/ground_truth.json`. The image and its ground-truth entry are written from the same data, so
each image shows exactly the values its entry lists. The generator is seeded, so every run writes the same files.

- **Both clinics:** 5 reports belong to `Clinic_A` and 5 to `Clinic_B`, each with a patient id of that clinic
  (`A-` or `B-` followed by 4 digits) and a report date in November 2026.
- **Values in every flag band:** across the set, every biomarker appears at least once below, inside and above its
  reference range, so every flag is tested. 8 reports show all five biomarkers. Two are partial panels:
  `lab_05.png` shows 3 and `lab_10.png` shows 4. That makes 47 biomarker values in all.
- **Layout:** a clinic header, the patient id and date, then a table with the columns Test, Result, Unit and
  Reference range. The columns have wide gaps because, as the task card (`docs/tasks/M4.md`) records, a test image
  drawn as `WBC   3.5 10^3/uL` came back from RapidOCR as `WBC3.510^3/uL`, with the value and unit run together.
  The text uses Pillow's built-in font.
- **Synthetic only:** every report carries the line "Synthetic report for testing. Not real patient data."

**The two methods.** Each method asks one model once, with no retry, and both must answer in the same JSON shape.

| Method | Steps | Model in the measured run | Runs in |
|---|---|---|---|
| `VLM_NIM` | The image goes straight to the vision model with a prompt that names the five biomarkers and their units | NIM `nvidia/nemotron-3.5-super-vl-120b-a12b` | `CLOUD_NIM` only |
| `OCR_LLM` | RapidOCR reads the image's text on the CPU; the chat model turns that text into JSON | RapidOCR, then NIM `nvidia/nemotron-3.5-super-vl-120b-a12b` as the chat model | Both modes; the only lab path in `AIRGAPPED_LOCAL` |

The project first used NIM `meta/llama-3.2-11b-vision-instruct` for vision and `meta/llama-3.3-70b-instruct` for
chat. NVIDIA retired both (the API answers HTTP 410 Gone), so the team moved both roles to
`nvidia/nemotron-3.5-super-vl-120b-a12b`, with thinking turned off for chat.

**What the parser checks.** Before any model call it refuses a file over 5 MiB, a file that does not start with the
PNG or JPEG signature, and an image Pillow cannot decode. After the call it refuses a reply that is not a JSON
object, that has no biomarker list, or that has a non-numeric value, a bad date, NaN or Infinity. It keeps only the
five contract biomarkers. **The model never sets a flag:** `flag_for` computes it from the reference ranges in
`src/core/constants.py`, with both bounds counted as NORMAL. The clinic of the result always comes from the
caller, never from the reply, and a report whose patient id belongs to the other clinic raises
`CrossTenantAccessError`. All of this is checked by `tests/acceptance/test_m4_vision.py`.

**Measure.** The benchmark run (`eval/run_all_benchmarks.py`) parses all 10 images with each method in
`CLOUD_NIM` mode and scores each reply against `ground_truth.json`. A **field** is the patient id, the report date,
or the value or the unit of one biomarker in the ground truth. Values must match within 1e-9 and everything else
must match exactly. **Field accuracy** is the number of correct fields divided by all ground-truth fields of all
images, and a failed image counts all its fields as wrong. The clinic (`tenant_id`) is not scored, because it comes
from the caller, not from the image. **Latency** is timed around each parse call. The OCR engine was loaded once
before timing began, so its start-up time is not counted.

## 5.3.2 Results

| Method | Fields correct | Field accuracy | Failed images | Mean latency | Median latency |
|---|---|---|---|---|---|
| `VLM_NIM` | 114 / 114 | 1.0 | 0 of 10 | 16,980 ms | 13,486 ms |
| `OCR_LLM` | 114 / 114 | 1.0 | 0 of 10 | 3,047 ms | 2,951 ms |

Source: `eval/results/vision_accuracy.json`, keys `methods.VLM_NIM` and `methods.OCR_LLM` (run of 2026-12-03,
`CLOUD_NIM` mode).

**Both methods read every field correctly.** Each read all 114 fields of the 10 reports: 10 patient ids, 10 report
dates, and the value and unit of all 47 biomarker values (10 + 10 + 2 × 47 = 114). Neither returned a biomarker that
was not on the report. Because every value was read correctly and the flag is computed from the value, every LOW,
NORMAL and HIGH flag in the results is also correct.

**The OCR path was much faster.** Its mean latency was 3,047 ms against 16,980 ms for the vision path, so the vision
path took about 5.6 times as long on average (16,980 / 3,047 ≈ 5.6). The vision path also varied more from image to
image: its slowest report, `lab_07.png`, took 45,658 ms, while the OCR path's slowest, also `lab_07.png`, took
3,701 ms. On these clean images the vision model's extra step brings no accuracy gain, so the OCR path is the better
choice here: it is faster, and it is the same path that runs air-gapped.

## 5.3.3 Failure examples

**Neither method misread a field in this run**, so there is no measured failure to show: every per-image `wrong`
list in `vision_accuracy.json` is empty. That is a result about these 10 clean images, not proof that the methods
never fail (Section 5.3.4). Two weak points are visible in how the methods work, though neither caused an error
here:

- **`OCR_LLM` loses the table.** RapidOCR returns the table one cell per line (name, then value, then unit, then
  range), so the chat model has to pair each name with its value again. On a crooked or crowded scan, a skipped cell
  would shift every value after it onto the wrong biomarker.
- **`VLM_NIM` depends on one large cloud model.** It needs the cloud, its latency is high and varies widely, and when
  the model is retired the path stops working until the model is replaced, as happened during this project.

## 5.3.4 Limitations

- **Clean images are easier than real scans.** The 10 reports are drawn by a program: straight, sharp, one font, no
  stamps, handwriting or creases. The perfect scores above are an upper bound on how the methods would do on real
  scanned reports, not an estimate of it.
- **Ten images is a small test set.** The run shows that both methods can read this layout. It cannot tell the two
  methods apart on accuracy, since both scored the same.
- **Only `CLOUD_NIM` was measured.** In `AIRGAPPED_LOCAL` mode `OCR_LLM` uses the local Ollama chat model instead,
  and its accuracy there was not measured.
- **Images go to the cloud unredacted.** In `VLM_NIM` the image is sent to NIM as it is; only the text prompt of a
  vision call is redacted (Section 7). This is acceptable here only because every report is synthetic (design spec,
  section 11). With real patient reports, the image would need redaction first, or the `OCR_LLM` path in
  `AIRGAPPED_LOCAL` mode.
- **No vision model in air-gapped mode.** `LLMRouter.chat_vision()` refuses in `AIRGAPPED_LOCAL`
  (`src/core/llm_router.py`), so there `OCR_LLM` is the only method.
- **Five biomarkers only.** Any other test on a report, such as platelets or sodium, is dropped, by design.
