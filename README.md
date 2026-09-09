# VLM Dataset - NASA Photojournal Mars

Scrapes the [NASA Photojournal Mars gallery](https://science.nasa.gov/photojournal/galleries/pj-mars/)
into `(media, text)` pairs for VLM fine-tuning, with full provenance per pair.

## Run

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python scrape.py --limit 5         # smoke test
python scrape.py --limit 100       # custom
python scrape.py --all             # whole gallery (~12,870 items, ~1.5 TB)
```

Re-running skips completed items. Ctrl-C and re-run to resume.

Useful flags: `--out DIR`, `--workers N`, `--metadata-only`, `--max-file-mb N`,
`--skip-mime image/tiff`, `--fresh`.

## Output

```
data/
├── image/PIA26673/      PIA26673.jpg  PIA26673.tif  PIA26673.xml  PIA26673.json
├── animation/PIA26673/  PIA26673.gif  PIA26673.xml  PIA26673.json
├── video/
├── manifest.jsonl       flat (media → text) pairs
├── sft_manifest.jsonl   LLaVA / ShareGPT conversation format
├── dataset_card.json    run parameters + statistics
└── _state/              resume checkpoint
```

One PIA can span folders — PIA26673's jpg/tif are images, its gif is an animation. The shared PIA ID links them.

Folder is chosen by mime: `image/gif` → `animation`, `video/*` → `video`,
other `image/*` → `image`.

## Metadata

Each sidecar carries PIA, title, credit, image addition date, publish/modified dates,
mission, spacecraft, instrument, target, keywords, the science.nasa.gov URL, the legacy
`photojournal.jpl.nasa.gov/catalog/PIA…` URL, license, scrape timestamp, and version.
Each asset carries source URL, mime, bytes, sha256, and dimensions.

Text fields: `description_raw`, `description_clean` (this is the `text` used in the manifests), `alt_text`, `title`, `excerpt`, and
`cleaning_rules_applied` recording which rules fired.

## Two traps this handles

- **The media API's URLs transcode.** `source_url` points at `/dynamicimage/assets/…`, an image *resizer*. So asking it for `PIA26673.tif` returned a JPEG named `.tif`. The scraper rewrites to `/content/dam/…` for the genuine original.
- **Figures link thumbnails.** `<a href="…figA.jpg"><img src="…figA_thumb.jpg">` — the
  scraper follows the anchor, archiving the 460 KB figure, not the 80 KB preview.