#!/usr/bin/env python
"""Build a shareable sample page: N random still images from chosen instruments with their two JSON files.

Writes <out>/sample.html (10 per page, prev/next), <out>/sample_media/<record_id>.jpg (downscaled copies,
fetched from Box through the API when the local media was pruned) and <out>/sample.zip with both.

  .venv/bin/python review/build_sample.py --out ~/Desktop/GT/PRL --per-instrument 34 33 33
"""
import argparse, io, json, pathlib, random, shutil, sys, zipfile
from concurrent.futures import ThreadPoolExecutor

from PIL import Image

Image.MAX_IMAGE_PIXELS = None   # NASA panoramas exceed PIL's bomb threshold; our own files

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import box_upload as box  # noqa: E402  (Box API helpers; token from rclone.conf)

INSTRUMENTS = {"Mastcam": ["Mastcam"], "Mastcam-Z": ["Mastcam-Z"], "Pancam": ["Panoramic Camera"]}
MAX_PX = 1600
PAGE = 10


def pick(per, seed):
    rows = [json.loads(l) for l in open(ROOT / "data_llm" / "records.jsonl")]
    rng = random.Random(seed); out = []
    for (name, inst), n in zip(INSTRUMENTS.items(), per):
        pool = [r for r in rows if r["instrument"] == inst and r["media_class"] == "image"
                and not r["is_thumbnail"] and not r["needs_review"]]
        pool.sort(key=lambda r: r["record_id"])
        chosen = rng.sample(pool, n)
        for r in chosen: r["_group"] = name
        out += chosen
    rng.shuffle(out)
    return out


def fetch_bytes(rel):
    """Local media if present, else download from Box (folder-id walk, no path lookups)."""
    local = ROOT / "data_llm" / rel
    if local.exists(): return local.read_bytes()
    cls, unit, name = rel.split("/")
    fid = box.child_folder(fetch_bytes.ids[cls], unit)
    items = box.api("GET", f"{box.API}/folders/{fid}/items", params={"fields": "name", "limit": 100}).json()["entries"]
    fileid = next(i["id"] for i in items if i["name"] == name)
    r = box.api("GET", f"{box.API}/files/{fileid}/content"); r.raise_for_status()
    return r.content


def shrink(data, dst):
    im = Image.open(io.BytesIO(data)); im.draft("RGB", (MAX_PX, MAX_PX)); im.thumbnail((MAX_PX, MAX_PX))
    im.convert("RGB").save(dst, "JPEG", quality=85, optimize=True)
    return im.size


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--per-instrument", type=int, nargs=3, default=[34, 33, 33], metavar=("MASTCAM", "MASTCAMZ", "PANCAM"))
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    media = a.out / "sample_media"; media.mkdir(parents=True, exist_ok=True)
    rows = pick(a.per_instrument, a.seed)

    root_id = box.child_folder("0", box.BOX_PATH)
    fetch_bytes.ids = {c: box.child_folder(root_id, c) for c in box.CLASSES}

    def one(r):
        rel = r["media_path"].removeprefix("data_llm/")
        unit_dir = ROOT / "data_llm" / pathlib.Path(rel).parent
        uid = r["record_id"]
        dst = media / f"{uid}.jpg"
        src_local = (ROOT / "data_llm" / rel).exists()
        if not dst.exists(): shrink(fetch_bytes(rel), dst)
        return {"id": uid, "group": r["_group"], "img": f"sample_media/{uid}.jpg", "from_box": not src_local,
                "scraped": json.load(open(unit_dir / f"{uid}.json")),
                "vlm": json.load(open(unit_dir / f"{uid}_VLM.json"))}
    with ThreadPoolExecutor(3) as ex: items = list(ex.map(one, rows))
    print(f"{len(items)} items, {sum(i['from_box'] for i in items)} fetched from Box, "
          f"media {sum(f.stat().st_size for f in media.iterdir())/1e6:.1f} MB")

    for it in items:                      # trim bulk that is not useful on a review page
        it["vlm"].pop("usage", None)
    data = json.dumps({"items": items, "page": PAGE}, ensure_ascii=False).replace("</", "<\\/")
    html = (ROOT / "review" / "sample_template.html").read_text().replace("/*DATA*/", data)
    (a.out / "sample.html").write_text(html)
    with zipfile.ZipFile(a.out / "sample.zip", "w", zipfile.ZIP_DEFLATED) as z:
        z.write(a.out / "sample.html", "sample.html")
        for f in sorted(media.iterdir()): z.write(f, f"sample_media/{f.name}")
    print(f"wrote {a.out/'sample.html'} and {a.out/'sample.zip'} ({(a.out/'sample.zip').stat().st_size/1e6:.1f} MB)")


if __name__ == "__main__":
    main()
