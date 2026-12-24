# VLM Dataset - NASA Photojournal Mars

> Labelling now goes through the school-funded Azure AI Foundry endpoint (`PROVIDER="foundry"`, deployment name in `CLAUDE_MODEL`,
> `FOUNDRY_ENDPOINT`/`FOUNDRY_API_KEY` in `.env`). Set `PROVIDER="claude"` to use a direct Anthropic key again.

> **Box upload:** `scrape.py` no longer uploads in-loop (`UPLOAD=""`). Run `.venv/bin/python box_upload.py --loop`
> beside `run_all.sh`; it mirrors `data_llm/` to Box through the Box API using rclone's token (rclone itself crawls
> on Box's flat 17K-folder layout). State: `data_llm/_state/box_since`.

Scrapes the [NASA Photojournal Mars gallery](https://science.nasa.gov/photojournal/galleries/pj-mars/)
into annotated `(image, text)` pairs for VLM fine-tuning.

## Run

```bash
source .venv/bin/activate      # first time: python3 -m venv .venv && pip install -r requirements.txt
python scrape.py
```

No arguments. Everything is set in the CONFIG block at the top of `scrape.py`:

| | |
|---|---|
| `WEBPAGES = 100` | how many NEW pages to collect per run |
| `LIST_OFFSET = 0` | skip this many newest gallery items first (to sample older pages) |
| `ANNOTATE` / `USE_VISION` | run Gemini; send the image as well as the text |
| `REANNOTATE` | re-label everything on disk without re-scraping (for tuning `prompts.py`). Off, a run still labels any unit whose earlier Gemini call failed |
| `MODEL` | `gemini-3.8-flash`, key read from `.env` as `GEMINI_API_KEY` |
| `TEMPERATURE = 0.0` | Gemini sampling temperature; 0 for reproducible labels |
| `SEED = 42` | fixed sampling seed; with temperature 0 repeat calls return identical labels |
| `UPLOAD = "box:Mars-Photojournal"` | rclone remote to mirror the output into after each run; `""` disables. Set up once with `rclone config` (Box OAuth in the browser) |
| `PRUNE_LOCAL_MEDIA` | delete local media after a successful upload (JSON kept) |
| `VIDEO_FRAMES = 4` | frames sampled evenly from each MP4 and sent to Gemini (needs `ffmpeg` on PATH); recorded as `frames_sampled` |

Re-running collects the *next* batch — already-collected pages are skipped.
`./run_all.sh` repeats runs of `WEBPAGES` pages, uploading after each, until the gallery is exhausted.

## Output: one image per folder, two label files

```
data_llm/
├── image/PIA26671/       PIA26671.jpg  PIA26671.json  PIA26671_VLM.json
├── image/PIA26671_figA/  ...           (NASA's figure A, its own description)
├── animation/PIA26673__animation/
├── records.jsonl         one row per image, scraped + VLM merged
└── _state/               resume checkpoint
```

**`<unit>.json` — scraped only.** Never touched by a model: `spacecraft`
(`"Curiosity (Rover)"`), `instrument`, `mission`, `target`, `credit`, `url`,
`date`, `raw_text`, and the per-image `description` slice.

**`<unit>_VLM.json` — Gemini only.**

| field | |
|---|---|
| `description` | NASA's caption with credit, mission-program and navigation boilerplate removed. For a figure: the parent image's filtered caption followed by the figure's own sentence(s) |
| `figure_text` | figures only: the figure's own sentence(s) alone |
| `image_type` | one of 14 categories |
| `geology_terms` | from a controlled vocabulary |
| `sol` | Martian day as an integer, `null` if unstated |
| `lmst` | Local Mean Solar Time `"HH:MM:SS"`, `null` if unstated |
| `acquisition_date` | Earth date captured, `"YYYY-MM-DD"`, read literally, `null` if unstated |

A page with several distinct figures becomes several folders, each named with
NASA's own figure label. NASA writes figure captions as discrete paragraphs
("Figure C is an annotated version…"), so a figure's `description` is the parent
image's filtered caption plus that sentence: the pair carries the page's context,
and `figure_text` keeps the figure-only wording.

## VQA benchmark (100 images, 365 questions)

`benchmark/` holds the benchmark: `vqa_sample.jsonl` (one row per question: `question`, `question_type`,
`choices`, `correct_choices`, `answer`, image path), `vqa_sample_choices.json` (candidate lists),
`vqa_sample_labels.json` (per-image labels), `sample_media/` (the 100 Mastcam / Mastcam-Z / Pancam images)
and `vqa_sample.html` (offline viewer, open in a browser).

```bash
.venv/bin/python review/vqa_eval.py --probe          # one question per model (access check)
.venv/bin/python review/vqa_eval.py --models <name>  # image + question only, no caption; resumable
.venv/bin/python review/vqa_score.py --judge         # scores -> review/vqa_eval/scores.json
```

Models and their API providers are listed in `MODELS` at the top of `review/vqa_eval.py`; add a line there
to test another model. Keys are read from `.env`. Q1 is scored by accuracy, select-all questions by recall
and F1, and the free-text Q6 by an LLM judge against the quoted NASA caption (`JUDGE_MODEL` in `vqa_score.py`).
`review/build_vqa_sample.py --out benchmark` rebuilds the questions from `benchmark/sample.html` (the 100 sampled
images with their scraped and VLM labels, written by `review/build_sample.py`) and the annotation files in
`review/vqa_annotations/` and `review/vqa_q6/`.

## How the labels stay honest

- **`description` is verbatim by construction.** The model returns paragraph
  *numbers* to keep, never the text, so it cannot reword or mangle punctuation it
  never retypes. (It did exactly that when asked to echo the text: NASA's
  `“Turbio”` came back as `‒Turbio–`.)
- **`sol` / `lmst` are read, not computed.** The prompt forbids deriving a sol
  from an Earth date or a time from lighting. For a range ("between 3:55 and
  4:51 p.m.") it takes the start; a nearby sunset time is not an acquisition time.
- **`image_type` is cross-checked** against the set of types the scraped instrument can
  produce (`INSTRUMENT_RULES`). A label outside that set sets `needs_review` in
  `records.jsonl`; scene cameras (Mastcam, Navcam, Pancam) have no rule.
- **Ranges take the first value.** A mosaic or video shot over several sols or dates gets
  the first sol/date, like the lmst range rule. Context maps and other locator figures
  beside a main image are a different observation and get null sol/date.

## Notes on the source data

- **TIFs are skipped.** Lossless twins of the jpg; ~92% of bytes, no extra signal.
- **The media API's URLs transcode.** `source_url` points at an image *resizer* —
  ask it for a `.tif` and you get a JPEG named `.tif`. Rewritten to `/content/dam/`.
- **Many of NASA's full-size figure links are dead** (they 301 to a landing page).
  The scraper tries full-size first, falls back to the thumbnail, records
  `is_thumbnail`, and rejects HTML so a dead link is never saved as an image.
- **Thumbnail duplicates are dropped** by perceptual hash when they just restate
  the main image; a thumbnail showing genuinely different content is kept.
- **`THINKING_BUDGET = 0`.** 3.x Flash thinks by default (hundreds to thousands of billed
  tokens per image) with no label change on our task. Raise it only if QA shows errors.
- **`LLM_DELAY = 1.0`** suits the paid tier. The free tier caps at 15 req/min — use 4.2 there.
