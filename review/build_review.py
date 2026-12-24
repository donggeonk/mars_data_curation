#!/usr/bin/env python
"""Build review/needs_review.html: an offline page to check and fix the records flagged needs_review.

Reads data_llm/records.jsonl, copies nothing (media must already sit in review/media/, same layout as
data_llm/), extracts 4 poster frames for video files with ffmpeg, and embeds everything in one HTML file.
Decisions are kept in the browser (localStorage) and exported as review/needs_review_fixes.json.
"""
import json, pathlib, subprocess, sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import prompts  # noqa: E402

REVIEW, MEDIA = ROOT / "review", ROOT / "review" / "media"
FIELDS = ("record_id", "pia_id", "fig_label", "media_class", "mime_type", "title", "url", "date", "instrument",
          "spacecraft", "mission", "image_type", "image_type_rule", "geology_terms", "sol", "lmst",
          "acquisition_date", "description", "figure_text")


def frames(rel):
    """4 jpg frames for a video, next to it in review/media; returns their paths relative to review/."""
    src = MEDIA / rel
    out = []
    for i, pct in enumerate((5, 35, 65, 95)):
        f = src.with_name(f"{src.stem}_f{i}.jpg")
        if not f.exists():
            dur = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0",
                                  str(src)], capture_output=True, text=True).stdout.strip()
            t = float(dur or 0) * pct / 100
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", f"{t:.2f}", "-i", str(src), "-frames:v", "1",
                            "-vf", "scale=1024:-1", str(f)], capture_output=True)
        if f.exists(): out.append(f"media/{f.relative_to(MEDIA).as_posix()}")
    return out


rows = []
for line in open(ROOT / "data_llm" / "records.jsonl"):
    r = json.loads(line)
    if not r.get("needs_review"): continue
    rel = pathlib.Path(r["media_path"]).relative_to("data_llm")
    row = {k: r.get(k) for k in FIELDS}
    row["media"] = f"media/{rel.as_posix()}" if (MEDIA / rel).exists() else None
    row["frames"] = frames(rel) if row["media"] and r["mime_type"].startswith("video/") else []
    rows.append(row)
missing = sum(1 for r in rows if not r["media"])

data = {"rows": rows, "types": prompts.IMAGE_TYPE_DEFS, "terms": prompts.GEOLOGY_TERMS}
html = (REVIEW / "template.html").read_text().replace("/*DATA*/", json.dumps(data, ensure_ascii=False).replace("</", "<\\/"))
(REVIEW / "needs_review.html").write_text(html)
print(f"{len(rows)} records, {missing} without media → review/needs_review.html")
