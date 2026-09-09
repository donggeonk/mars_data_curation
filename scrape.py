#!/usr/bin/env python3
"""NASA Photojournal Mars -> annotated VLM dataset.

    python scrape.py

Scrapes the next WEBPAGES items not already collected, then labels them:
  1. rules  - instrument implies spacecraft_class + image_type (free, no LLM)
  2. Gemini - clean_caption, geology_terms, qa_pairs (image + text)

Prompts and label taxonomies live in prompts.py.

Everything is configured below. Re-run to collect the next batch.
"""
from __future__ import annotations

import concurrent.futures, hashlib, html, io, json, os, re, threading, time
from datetime import datetime, timezone
from pathlib import Path

import requests
from bs4 import BeautifulSoup
from dotenv import load_dotenv
from PIL import Image
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

import prompts
from prompts import GEOLOGY_TERMS, IMAGE_TYPES, SPACECRAFT_CLASSES  # noqa: F401

# NASA panoramas reach 220 megapixels; these are trusted files, not user uploads.
Image.MAX_IMAGE_PIXELS = None

# ============================== CONFIG ==============================
WEBPAGES = 10               # how many NEW items to scrape per run
OUT = "data_llm"            # output root
ANNOTATE = True             # False = scrape + rules only, no LLM
REANNOTATE = False          # True = re-annotate everything already collected
                            #        (for iterating on prompts.py)
USE_VISION = True           # send the image to Gemini (False = text-only)
MODEL = "gemini-3.5-flash-lite"
VISION_MAX_PX = 1024        # downscale before upload; Gemini caps resolution anyway
SKIP_MIMES = {"image/tiff"}  # TIFs are lossless twins of the jpg; huge, no extra signal
WORKERS = 2                 # parallel items (NASA rate-limits above this)
DELAY = 0.6                 # min seconds between requests
# ====================================================================

ROOT = Path(__file__).parent
load_dotenv(ROOT / ".env")
API_KEY = os.getenv("GEMINI_API_KEY")

BASE = "https://science.nasa.gov"
GALLERY = f"{BASE}/photojournal/galleries/pj-mars/"
LIST_API = f"{BASE}/wp-json/smd/v1/content-list/"
POST_API = f"{BASE}/wp-json/wp/v2/posts"
MEDIA_API = f"{BASE}/wp-json/wp/v2/media"
TERM_API = f"{BASE}/wp-json/wp/v2/science-org"
CATEGORY = 19797                 # category: Photojournal
MARS_ORGS = "20048,20049,20050"  # science-org: Mars, Deimos, Phobos
TARGET_IDS = {20048, 20049, 20050}
BUCKETS = {20336: "mission", 20539: "spacecraft", 20690: "instrument", 21016: "keywords"}
LICENSE = "Public Domain / NASA media usage guidelines"
CLASSES = ("image", "video", "animation")

# --- media classification: by mime, because the site's extensions lie ---
MIME_CLASS = {"image/gif": "animation",
              "image/jpeg": "image", "image/jpg": "image", "image/png": "image",
              "image/tiff": "image", "image/webp": "image", "image/bmp": "image",
              "video/mp4": "video", "video/quicktime": "video", "video/webm": "video",
              "video/x-msvideo": "video", "video/mpeg": "video"}
EXT_MIME = {".gif": "image/gif", ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
            ".png": "image/png", ".tif": "image/tiff", ".tiff": "image/tiff",
            ".webp": "image/webp", ".bmp": "image/bmp", ".mp4": "video/mp4",
            ".mov": "video/quicktime", ".avi": "video/x-msvideo",
            ".webm": "video/webm", ".mpg": "video/mpeg", ".mpeg": "video/mpeg"}

# ===================== RULE-BASED LABEL MAPPING =====================
# instrument substring -> (spacecraft_class, image_type, specificity)
# Higher specificity wins when an item lists several instruments.
INSTRUMENT_RULES = [
    ("mahli", "rover", "rock_closeup", 3),
    ("hand lens", "rover", "rock_closeup", 3),
    ("sherloc", "rover", "spectrum_chart", 3),   # Raman spectra
    ("watson", "rover", "rock_closeup", 3),      # SHERLOC context imager
    ("pixl", "rover", "microscopic", 3),         # X-ray element maps
    ("chemcam", "rover", "telescopic_rmi", 3),
    ("supercam", "rover", "telescopic_rmi", 3),
    ("hirise", "orbiter", "orbital_image", 3),
    ("context camera", "orbiter", "orbital_image", 3),
    ("ctx", "orbiter", "orbital_image", 3),
    ("crism", "orbiter", "spectrum_chart", 3),
    ("sharad", "orbiter", "radargram", 3),
    ("marsis", "orbiter", "radargram", 3),
    ("themis", "orbiter", "thermal", 3),
    ("descent imager", "rover", "surface_landscape", 2),
    ("hazard avoidance", "rover", "rover_diagnostics", 2),
    ("mastcam", "rover", "surface_landscape", 1),
    ("navigation camera", "rover", "surface_landscape", 1),
    ("navcam", "rover", "surface_landscape", 1),
    ("panoramic camera", "rover", "surface_landscape", 1),
]
# spacecraft name substring -> class (fallback when no instrument is listed)
SPACECRAFT_HINTS = [("rover", "rover"), ("helicopter", "helicopter"),
                    ("orbiter", "orbiter"), ("odyssey", "orbiter"),
                    ("express", "orbiter"), ("maven", "orbiter"),
                    ("clipper", "flyby"), ("lander", "lander"),
                    ("viking", "lander"), ("phoenix", "lander"), ("insight", "lander")]

# ======================= DESCRIPTION CLEANING =======================
# (name, pattern, length_guarded). Only more_info is guarded, since
# "More information about ..." can legitimately open real prose.
RULES = [(n, re.compile(p, re.I), g) for n, p, g in [
    ("download_link", r"^\s*click here (for|to)\b", 0),
    ("download_link", r"^\s*(view|download)\s+(the\s+)?(full|larger|high[- ]res\w*|original)\b", 0),
    ("jpl_management", r"\b(jet propulsion laboratory|jpl)\b.{0,240}?(managed by caltech|"
                       r"manages? .{0,60}for nasa|leads the .{0,40}mission|a division of caltech|"
                       r"is managed for nasa|on behalf of nasa)", 0),
    ("jpl_management", r"\bwas (built|developed|designed and built)\b.{0,120}?"
                       r"\bjet propulsion laboratory\b", 0),
    ("jpl_management", r"\b(malin space science systems|arizona state university|caltech|"
                       r"los alamos national laboratory|lockheed martin)\b.{0,200}?"
                       r"\b(built|operates?|manages?|designed|developed)\b", 0),
    ("more_info", r"^\s*(for )?more (information|about|details|on)\b", 1),
    ("more_info", r"^\s*(additional information|to learn more|for more, visit)\b", 1),
    ("bare_url", r"^\s*(https?://)?(www\.)?[\w.-]+\.(gov|com|org|net|edu)(/[^\s]*)?[\s.,;]*$", 0),
    ("image_credit", r"^\s*(image |photo |video )?credits?\s*[:—-]", 0),
]]
GUARD_CHARS = 600


# ============================== HELPERS =============================
def text_of(node):
    return re.sub(r"\s+", " ", node.get_text(" ", strip=True)).strip()


def html_text(raw):
    return text_of(BeautifulSoup(raw or "", "html.parser"))


def safe_name(v):
    return re.sub(r"[^\w.-]+", "_", v or "").strip("._") or "asset"


def original_url(url):
    """/dynamicimage/ is a resizer that transcodes (ask it for a .tif, get a JPEG);
    /content/dam/ serves the genuine original."""
    return url.split("?")[0].replace("/dynamicimage/assets/", "/content/dam/") if url else url


FMT_DIR = re.compile(r"/(jpeg|jpg|tiff|tif|png|gif|mp4|mov|movies?|animations?)/([^/]+)$", re.I)


def candidates(url):
    """Some files sit under a format subfolder that exists only in the resizer
    namespace, so fall back progressively rather than losing the asset."""
    out = [url]
    flat = FMT_DIR.sub(r"/\2", url)
    if flat != url:
        out.append(flat)
    if "/content/dam/" in url:
        out.append(url.replace("/content/dam/", "/dynamicimage/assets/"))
    return out


def classify(mime, url):
    mime = (mime or "").split(";")[0].strip().lower()
    if mime in MIME_CLASS:
        return MIME_CLASS[mime], mime
    by_ext = EXT_MIME.get(os.path.splitext(url.split("?")[0])[1].lower())
    return (MIME_CLASS[by_ext], mime or by_ext) if by_ext else (None, mime or None)


def boilerplate_rule(text):
    for name, pattern, guarded in RULES:
        if guarded and len(text) > GUARD_CHARS:
            continue
        if pattern.search(text):
            return name
    return None


def is_404(exc):
    """A missing term/attachment is data. Anything else (403 rate limit, 5xx)
    must surface instead of silently emptying the metadata."""
    r = getattr(exc, "response", None)
    return r is not None and r.status_code == 404


# ================================ HTTP ==============================
class Fetcher:
    def __init__(self):
        self.last, self.lock = 0.0, threading.Lock()
        self.terms, self.tlock = {}, threading.Lock()
        retry = Retry(total=5, backoff_factor=1.5, raise_on_status=False,
                      status_forcelist=(403, 408, 429, 500, 502, 503, 504),
                      allowed_methods=frozenset({"GET"}))
        self.s = requests.Session()
        self.s.mount("https://", HTTPAdapter(max_retries=retry, pool_maxsize=16))
        self.s.headers.update({"User-Agent": "MarsFoundationModel-DataCuration (research)"})

    def _wait(self):
        with self.lock:
            time.sleep(max(0.0, DELAY - (time.monotonic() - self.last)))
            self.last = time.monotonic()

    def json(self, url, params=None):
        self._wait()
        r = self.s.get(url, params=params, timeout=90)
        r.raise_for_status()
        return r.json()

    def stream(self, url):
        self._wait()
        r = self.s.get(url, stream=True, timeout=(30, 300))
        r.raise_for_status()
        return r

    def term(self, tid):
        with self.tlock:
            if tid in self.terms:
                return self.terms[tid]
        try:
            t = self.json(f"{TERM_API}/{tid}")
        except Exception as exc:
            if not is_404(exc):
                raise
            t = {}
        with self.tlock:
            self.terms[tid] = t
        return t


# =============================== SCRAPE =============================
def list_new(fetcher, want, done_ids):
    """Next `want` gallery items not already collected (newest first)."""
    out, page = [], 1
    while len(out) < want:
        block = fetcher.json(LIST_API, {
            "categories": str(CATEGORY), "science_org": MARS_ORGS, "post_types[]": "post",
            "number_of_items": 100, "current_page": page, "paged": page,
            "order": "DESC", "orderby": "date", "response_format": "json"}).get("type", {})
        batch = block.get("content") or []
        if not batch:
            break
        for entry in batch:
            if str(entry.get("id")) not in done_ids:
                out.append(entry)
                if len(out) == want:
                    break
        page += 1
    return out


def description_nodes(soup):
    """Nodes between the 'Description' heading and the next NASA page block."""
    head = next((t for t in soup.find_all(["h1", "h2", "h3"])
                 if t.get_text(strip=True).lower() == "description"), None)
    nodes = []
    for sib in head.next_siblings if head else []:
        if getattr(sib, "name", None) is None:
            continue
        cls = " ".join(sib.get("class") or [])
        if "wp-block-nasa-blocks" in cls or "hds-topic-cards" in cls:
            break
        nodes.append(sib)
    return nodes


def read_description(nodes):
    raw, clean, fired = [], [], []
    for node in nodes:
        for para in ([node] if node.name == "p" else node.find_all("p")):
            t = text_of(para)
            if not t:
                continue
            raw.append(t)
            rule = boilerplate_rule(t)
            if rule:
                if rule not in fired:
                    fired.append(rule)
            else:
                clean.append(t)
    return "\n\n".join(raw), "\n\n".join(clean), fired


def new_asset(role, media_class, url, mime, **extra):
    a = dict(role=role, media_class=media_class, filename=os.path.basename(url.split("?")[0]),
             source_url=url, mime_type=mime, bytes=None, sha256=None, width=None, height=None,
             caption=None, local_path=None, note=None)
    a.update(extra)
    return a


def read_figures(nodes, known):
    """Annotated figures embedded in the description, absent from the download list."""
    out, seen = [], set()
    for node in nodes:
        for img in ([node] if node.name == "img" else node.find_all("img")):
            src = img.get("src") or ""
            if "assets.science.nasa.gov" not in src:
                continue
            url = original_url(src)
            # figures are a thumbnail wrapped in a link to the full-size asset
            anchor = img.find_parent("a")
            href = original_url(anchor.get("href", "")) if anchor else ""
            if "assets.science.nasa.gov" in href and os.path.splitext(href)[1].lower() in EXT_MIME:
                url = href
            name = os.path.basename(url)
            if name in known or name in seen:
                continue
            seen.add(name)
            media_class, mime = classify(None, url)
            if not media_class:
                continue
            fig = img.find_parent("figure")
            cap = (text_of(fig.find("figcaption")) if fig and fig.find("figcaption")
                   else img.get("alt")) or (text_of(anchor) if anchor else None)
            if cap:
                cap = re.sub(r"^click here (for|to view)\s*", "", cap, flags=re.I).strip()
            out.append(new_asset("figure", media_class, url, mime, caption=cap or None))
            seen.add(name)
    return out


def read_downloads(fetcher, post, soup):
    assets, by_name = [], {}
    for entry in ((post.get("acf") or {}).get("downloads") or []):
        mid = entry.get("file") if isinstance(entry, dict) else entry
        if not isinstance(mid, int):
            continue
        try:
            media = fetcher.json(f"{MEDIA_API}/{mid}")
        except Exception as exc:
            if not is_404(exc):
                raise
            continue
        url = original_url(media.get("source_url") or "")
        media_class, mime = classify(media.get("mime_type"), url)
        if not url or not media_class:
            continue
        det = media.get("media_details") or {}
        a = new_asset("download", media_class, url, mime,
                      width=det.get("width"), height=det.get("height"),
                      caption=html_text((media.get("caption") or {}).get("rendered")) or None)
        assets.append(a)
        by_name[a["filename"]] = a

    for anchor in soup.find_all("a", href=True):
        if not anchor.has_attr("download"):
            continue
        url = original_url(anchor["href"])
        if "assets.science.nasa.gov" not in url or os.path.basename(url) in by_name:
            continue
        media_class, mime = classify(None, url)
        if media_class:
            a = new_asset("download", media_class, url, mime)
            assets.append(a)
            by_name[a["filename"]] = a
    return assets


def read_terms(fetcher, ids):
    out = {k: [] for k in ("target", "mission", "spacecraft", "instrument", "keywords", "topics")}
    for tid in ids:
        term = fetcher.term(int(tid))
        name = html.unescape(term.get("name") or "")   # API returns &amp; etc.
        if not name:
            continue
        bucket = "target" if int(tid) in TARGET_IDS else BUCKETS.get(term.get("parent"), "topics")
        if name not in out[bucket]:
            out[bucket].append(name)
    return {k: sorted(v, key=str.lower) for k, v in out.items()}


def parse_item(fetcher, entry):
    post = fetcher.json(f"{POST_API}/{entry['id']}")
    acf = post.get("acf") or {}
    soup = BeautifulSoup((post.get("content") or {}).get("rendered", ""), "html.parser")
    nodes = description_nodes(soup)
    raw, clean, fired = read_description(nodes)
    downloads = read_downloads(fetcher, post, soup)
    assets = downloads + read_figures(nodes, {a["filename"] for a in downloads})
    pia = (acf.get("pia_number") or "").strip()
    credits = soup.find("div", class_="hds-credits")
    return {
        "pia_id": pia or safe_name(post.get("slug")),
        "post_id": post.get("id"),
        "title": html_text((post.get("title") or {}).get("rendered")),
        "url": post.get("link") or entry.get("permalink"),
        "legacy_url": post.get("migration_source_url") or None,
        "date": (acf.get("image_addition_date") or post.get("date") or "")[:10] or None,
        "credit": (re.sub(r"^credits?\s*:\s*", "", text_of(credits), flags=re.I)
                   if credits else None) or None,
        "license": LICENSE,
        "alt_text": ((post.get("featured_image") or {}).get("alt") or "").strip() or None,
        "raw_text": raw,
        "description_clean": clean,
        "cleaning_rules_applied": fired,
        **read_terms(fetcher, post.get("science-org") or []),
        "assets": assets,
        "scraped_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


def fetch_file(fetcher, asset, dest):
    if asset["mime_type"] in SKIP_MIMES:
        asset["note"] = "skipped by SKIP_MIMES"
        return
    if dest.exists() and dest.stat().st_size:
        asset["bytes"] = dest.stat().st_size
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    resp = err = None
    for url in candidates(asset["source_url"]):
        try:
            resp = fetcher.stream(url)
        except Exception as exc:
            err = exc
            continue
        if url != asset["source_url"]:
            asset["source_url"] = url
        break
    if resp is None:
        asset["note"] = f"request failed: {err}"
        return
    served = (resp.headers.get("Content-Type") or "").split(";")[0].strip().lower()
    digest, n = hashlib.sha256(), 0
    part = dest.with_suffix(dest.suffix + ".part")
    try:
        with part.open("wb") as fh:
            for chunk in resp.iter_content(1 << 20):
                fh.write(chunk)
                digest.update(chunk)
                n += len(chunk)
    except Exception as exc:
        part.unlink(missing_ok=True)
        asset["note"] = f"download failed: {exc}"
        return
    finally:
        resp.close()
    part.replace(dest)
    asset["bytes"], asset["sha256"] = n, digest.hexdigest()
    if served and asset["mime_type"] and served != asset["mime_type"]:
        asset["note"] = f"mime mismatch: expected {asset['mime_type']}, got {served}"
        asset["mime_type"] = served


# ========================= RULE-BASED LABELS ========================
def rule_labels(item):
    """Deterministic weak labels from instrument / spacecraft metadata.
    Most specific instrument wins when several are listed."""
    best = None
    for name in item["instrument"]:
        low = name.lower()
        for frag, sc, itype, spec in INSTRUMENT_RULES:
            if frag in low and (best is None or spec > best[2]):
                best = (sc, itype, spec)
    if best:
        return best[0], best[1]
    for name in item["spacecraft"]:
        low = name.lower()
        for frag, sc in SPACECRAFT_HINTS:
            if frag in low:
                return sc, None
    return "unknown", None


# =========================== LLM ANNOTATION =========================
def best_image(item, root):
    """Largest downloaded still image for this item, downscaled for upload."""
    stills = [a for a in item["assets"]
              if a["media_class"] == "image" and a["local_path"] and a["role"] == "download"]
    if not stills:
        return None
    path = root.parent / max(stills, key=lambda a: a["bytes"] or 0)["local_path"]
    try:
        im = Image.open(path)
        im.thumbnail((VISION_MAX_PX, VISION_MAX_PX))
        buf = io.BytesIO()
        im.convert("RGB").save(buf, "JPEG", quality=85)
        return buf.getvalue()
    except Exception:
        return None


def annotate(client, item, image_bytes):
    from google.genai import types
    system = prompts.SYSTEM_WITH_IMAGE if image_bytes else prompts.SYSTEM_TEXT_ONLY
    parts = []
    if image_bytes:
        parts.append(types.Part.from_bytes(data=image_bytes, mime_type="image/jpeg"))
    parts.append(prompts.build_user_prompt(item, bool(image_bytes)))
    resp = client.models.generate_content(
        model=MODEL, contents=parts,
        config=types.GenerateContentConfig(
            system_instruction=system,
            response_mime_type="application/json",
            response_schema=prompts.Annotation))
    out = json.loads(resp.text)
    out["model"] = MODEL
    out["used_vision"] = bool(image_bytes)
    out["annotated_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    usage = getattr(resp, "usage_metadata", None)
    if usage:
        out["tokens"] = {"in": usage.prompt_token_count, "out": usage.candidates_token_count}
    return out


# ============================== OUTPUT ==============================
def item_dir(root, media_class, pia):
    return root / media_class / pia


def build_records(root):
    """One record per (PIA, media_class). Rebuilt from sidecars every run."""
    records, seen = [], set()
    for media_class in CLASSES:
        for path in sorted((root / media_class).glob("*/*.json")):
            if path.name.endswith(".annotation.json"):
                continue
            item = json.loads(path.read_text(encoding="utf-8"))
            key = (item["pia_id"], media_class)
            if key in seen:
                continue
            seen.add(key)
            files = [a for a in item["assets"]
                     if a["media_class"] == media_class and a["local_path"]]
            if not files:
                continue
            primary = max(files, key=lambda a: a["bytes"] or 0)
            ann_path = path.with_name(f"{item['pia_id']}.annotation.json")
            ann = json.loads(ann_path.read_text(encoding="utf-8")) if ann_path.exists() else {}
            sc_rule, it_rule = rule_labels(item)   # recomputed, so rule edits apply
            rec = {
                "record_id": item["pia_id"] if media_class == "image"
                             else f"{item['pia_id']}__{media_class}",
                "pia_id": item["pia_id"],
                "media_path": primary["local_path"],
                "media_class": media_class,
                "mime_type": primary["mime_type"],
                "extra_files": [a["local_path"] for a in files if a is not primary],
                # scraped ground truth
                "url": item["url"], "date": item["date"], "credit": item["credit"],
                "title": item["title"], "mission": item["mission"],
                "spacecraft": item["spacecraft"], "instrument": item["instrument"],
                "keywords": item["keywords"], "raw_text": item["raw_text"],
                "license": item["license"],
                # rule baseline
                "spacecraft_class_rule": sc_rule, "image_type_rule": it_rule,
                # llm
                "spacecraft_class": ann.get("spacecraft_class"),
                "image_type": ann.get("image_type"),
                "clean_caption": ann.get("clean_caption"),
                "geology_terms": ann.get("geology_terms"),
                "other_terms": ann.get("other_terms"),
                "qa_pairs": ann.get("qa_pairs"),
                "visual_notes": ann.get("visual_notes"),
                "annotator_model": ann.get("model"),
                "used_vision": ann.get("used_vision"),
                "annotated_at": ann.get("annotated_at"),
            }
            # audit: rules vs llm
            agree = {}
            if ann:
                agree["spacecraft_class"] = ann["spacecraft_class"] == sc_rule
                if it_rule:
                    agree["image_type"] = ann["image_type"] == it_rule
            rec["agreement"] = agree
            rec["needs_review"] = (not ann) or (False in agree.values())
            records.append(rec)
    records.sort(key=lambda r: r["record_id"])
    (root / "records.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records), encoding="utf-8")
    return records


DONE_LOCK = threading.Lock()


def load_done(root):
    p = root / "_state" / "collected.json"
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return {}


def mark_done(root, post_id, pia):
    with DONE_LOCK:
        done = load_done(root)
        done[str(post_id)] = pia
        p = root / "_state" / "collected.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(done, indent=2, sort_keys=True), encoding="utf-8")


def process(fetcher, entry, root):
    item = parse_item(fetcher, entry)
    pia = item["pia_id"]
    for asset in item["assets"]:
        dest = item_dir(root, asset["media_class"], pia) / safe_name(asset["filename"])
        fetch_file(fetcher, asset, dest)
        if dest.exists():
            asset["local_path"] = str(dest.relative_to(root.parent))
    item["spacecraft_class_rule"], item["image_type_rule"] = rule_labels(item)

    payload = json.dumps(item, indent=2, ensure_ascii=False)
    touched = sorted({a["media_class"] for a in item["assets"] if a["local_path"]})
    for media_class in touched:
        d = item_dir(root, media_class, pia)
        d.mkdir(parents=True, exist_ok=True)
        (d / f"{pia}.json").write_text(payload, encoding="utf-8")
    if not touched:   # never lose an item whose downloads all failed
        d = root / "_state" / "records"
        d.mkdir(parents=True, exist_ok=True)
        (d / f"{pia}.json").write_text(payload, encoding="utf-8")
    mark_done(root, item["post_id"], pia)
    return item, touched


def main():
    root = (ROOT / OUT).resolve()
    for c in CLASSES:
        (root / c).mkdir(parents=True, exist_ok=True)

    fetcher = Fetcher()
    done = load_done(root)
    print(f"Already collected: {len(done)}. Looking for {WEBPAGES} new item(s)...")
    entries = list_new(fetcher, WEBPAGES, set(done))
    print(f"  found {len(entries)}")

    items, failures = [], []
    lock = threading.Lock()

    def run(entry):
        try:
            item, touched = process(fetcher, entry, root)
            with lock:
                items.append(item)
                print(f"  scraped {item['pia_id']}  {item['title'][:52]}")
        except Exception as exc:
            with lock:
                failures.append((entry.get("permalink"), repr(exc)))

    with concurrent.futures.ThreadPoolExecutor(max_workers=WORKERS) as pool:
        list(pool.map(run, entries))

    # ---- annotation ----
    if REANNOTATE:   # re-label everything on disk, not just this run's scrapes
        by_pia = {}
        for c in CLASSES:
            for p in sorted((root / c).glob("*/*.json")):
                if not p.name.endswith(".annotation.json"):
                    rec = json.loads(p.read_text(encoding="utf-8"))
                    by_pia.setdefault(rec["pia_id"], rec)
        items = list(by_pia.values())

    annotated = ann_failed = 0
    if ANNOTATE and items:
        if not API_KEY:
            print("\n! No GEMINI_API_KEY in .env. Skipping annotation.")
        else:
            from google import genai
            client = genai.Client(api_key=API_KEY)
            mode = "image + text" if USE_VISION else "text only"
            print(f"\nAnnotating {len(items)} item(s) with {MODEL} ({mode})...")
            for item in items:
                pia = item["pia_id"]
                targets = [item_dir(root, c, pia) for c in
                           sorted({a["media_class"] for a in item["assets"] if a["local_path"]})]
                if not REANNOTATE and any((d / f"{pia}.annotation.json").exists() for d in targets):
                    continue
                try:
                    img = best_image(item, root) if USE_VISION else None
                    ann = annotate(client, item, img)
                    for d in targets:
                        (d / f"{pia}.annotation.json").write_text(
                            json.dumps(ann, indent=2, ensure_ascii=False), encoding="utf-8")
                    annotated += 1
                    print(f"  annotated {pia}  {ann['image_type']:18} / {ann['spacecraft_class']:9}"
                          f" vision={'Y' if img else 'N'}")
                except Exception as exc:
                    ann_failed += 1
                    print(f"  ! {pia}: {type(exc).__name__} {str(exc)[:120]}")

    records = build_records(root)
    media = sum(a["bytes"] or 0 for c in CLASSES
                for p in (root / c).glob("*/*.json") if not p.name.endswith(".annotation.json")
                for a in json.loads(p.read_text())["assets"] if a["local_path"])
    print("\n=== summary ===")
    print(f"  scraped this run : {len(items)}   failed: {len(failures)}")
    print(f"  annotated        : {annotated}    failed: {ann_failed}")
    print(f"  total collected  : {len(load_done(root))}")
    print(f"  records.jsonl    : {len(records)}  (needs_review: "
          f"{sum(1 for r in records if r['needs_review'])})")
    print(f"  media on disk    : {media / 1e6:.0f} MB")
    for url, err in failures[:5]:
        print(f"  FAILED {url}: {err}")


if __name__ == "__main__":
    main()
