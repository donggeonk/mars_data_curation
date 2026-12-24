#!/usr/bin/env python3
"""NASA Photojournal Mars -> annotated VLM dataset.

    python scrape.py

Scrapes the next WEBPAGES items not already collected, then labels them:
Each image gets two files:
  <unit>.json      scraped facts only - never touched by a model
  <unit>_VLM.json  Gemini labels: description, image_type, geology_terms, sol, lmst,
                   acquisition_date
"""

from __future__ import annotations

import concurrent.futures, hashlib, html, io, json, os, re, subprocess, threading, time
from datetime import datetime, timezone
from pathlib import Path

import requests
from bs4 import BeautifulSoup
from dotenv import load_dotenv
from PIL import Image
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

import prompts
from prompts import GEOLOGY_TERMS, IMAGE_TYPES  # noqa: F401

# NASA panoramas reach 220 megapixels; these are trusted files, not user uploads.
Image.MAX_IMAGE_PIXELS = None

# ============================== CONFIG ==============================
WEBPAGES = 100               # how many NEW items to scrape per run
LIST_OFFSET = 0              # skip this many newest gallery items first (sample older pages)
OUT = "data_llm"             # output root
ANNOTATE = True             # False = scrape + rules only, no LLM
REANNOTATE = False          # True = re-annotate everything already collected
                            #        (for iterating on prompts.py)
USE_VISION = True           # send the image to Gemini (False = text-only)
PROVIDER = "foundry"        # "gemini" | "claude" (Anthropic API, CLAUDE_API_KEY) | "foundry" (same Claude code path through
                            #  Azure AI Foundry: FOUNDRY_ENDPOINT + FOUNDRY_API_KEY in .env, CLAUDE_MODEL = deployment name)
MODEL = "gemini-3.8-flash"  # Gemini model (PROVIDER="gemini")
CLAUDE_MODEL = "mono6-de00030634-claude-haiku-5-5"  # Foundry deployment; was "claude-sonnet-5-5" on PROVIDER="claude"
CLAUDE_EFFORT = "low"       # thinking depth on Claude; labels are extraction, not reasoning
TEMPERATURE = 0.0           # with SEED: identical labels on repeat calls (temperature alone still varied ~28% of units)
SEED = 42
THINKING_BUDGET = 0         # 3.x Flash "thinks" by default: ~500-2600 billed tokens per
                            # image for identical labels. 0 = off. Raise if QA shows errors.
VISION_MAX_PX = 1024        # downscale before upload; Gemini caps resolution anyway
VIDEO_FRAMES = 4            # frames sampled evenly from each video for Gemini (needs ffmpeg)
SKIP_MIMES = {"image/tiff"}  # TIFs are lossless twins of the jpg; huge, no extra signal
LLM_DELAY = 0.2             # seconds between Gemini calls (paid tier; free tier needs 4.2)
DUP_MAX_DIST = 96           # perceptual distance (0-256) below which a thumbnail
                            # figure counts as a duplicate of the item's main image
UPLOAD = ""                 # rclone remote:path to mirror OUT into after each run ("" = off). Box is too slow
                            # for rclone (see upload()); box_upload.py --loop mirrors OUT beside the run instead.
PRUNE_LOCAL_MEDIA = True   # after a successful upload delete local media (keeps JSON); REANNOTATE then needs re-download
WORKERS = 2                 # parallel items (NASA rate-limits above this)
DELAY = 0.6                 # min seconds between requests
# ====================================================================

ROOT = Path(__file__).parent
load_dotenv(ROOT / ".env")
API_KEY = os.getenv("GEMINI_API_KEY")
CLAUDE_API_KEY = os.getenv("CLAUDE_API_KEY")
FOUNDRY_ENDPOINT, FOUNDRY_API_KEY = os.getenv("FOUNDRY_ENDPOINT"), os.getenv("FOUNDRY_API_KEY")
IS_CLAUDE = PROVIDER in ("claude", "foundry")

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
MIME_EXT = {"image/jpeg": ".jpg", "image/png": ".png", "image/gif": ".gif",
            "image/tiff": ".tif", "image/webp": ".webp", "image/bmp": ".bmp",
            "video/mp4": ".mp4", "video/quicktime": ".mov", "video/webm": ".webm",
            "video/mpeg": ".mpg", "video/x-msvideo": ".avi"}
EXT_MIME = {".gif": "image/gif", ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
            ".png": "image/png", ".tif": "image/tiff", ".tiff": "image/tiff",
            ".webp": "image/webp", ".bmp": "image/bmp", ".mp4": "video/mp4",
            ".mov": "video/quicktime", ".avi": "video/x-msvideo",
            ".webm": "video/webm", ".mpg": "video/mpeg", ".mpeg": "video/mpeg"}

# ===================== RULE-BASED LABEL MAPPING =====================
# instrument substring -> (_, image_type, specificity); 2nd field is unused.
# Cross-check only (needs_review) - never the label: the set of image_types an
# instrument can plausibly produce. Most specific instrument wins when several are
# listed. Scene cameras (Mastcam, Navcam, Pancam) can show anything, so no row.
_ARM = {"rock_closeup", "microscopic", "rover_selfie", "rover_diagnostics"}
INSTRUMENT_RULES = [
    ("mahli", _ARM, 3),
    ("hand lens", _ARM, 3),
    ("sherloc", _ARM | {"spectrum_chart"}, 3),           # Raman spectra + WATSON photos
    ("watson", _ARM, 3),
    ("pixl", {"microscopic", "spectrum_chart", "rock_closeup"}, 3),
    ("chemcam", {"telescopic_rmi", "spectrum_chart", "rock_closeup"}, 3),
    ("supercam", {"telescopic_rmi", "spectrum_chart", "rock_closeup", "microscopic"}, 3),
    ("hirise", {"orbital_image", "orbital_map"}, 3),
    ("context camera", {"orbital_image", "orbital_map"}, 3),
    ("ctx", {"orbital_image", "orbital_map"}, 3),
    ("crism", {"spectrum_chart", "orbital_image", "orbital_map"}, 3),
    ("sharad", {"radargram", "orbital_map", "artist_concept"}, 3),
    ("marsis", {"radargram", "orbital_map", "artist_concept"}, 3),
    ("themis", {"thermal", "orbital_image", "orbital_map"}, 3),
    ("thermal emission imaging", {"thermal", "orbital_image", "orbital_map"}, 3),
    ("laser altimeter", {"orbital_map", "orbital_image"}, 3),
    ("descent imager", {"surface_landscape", "rock_closeup"}, 2),
    ("hazard avoidance", {"rover_diagnostics", "surface_landscape", "rock_closeup"}, 2),
]
# ============================== HELPERS =============================
def text_of(node):
    return re.sub(r"\s+", " ", node.get_text(" ", strip=True)).strip()


def html_text(raw):
    return text_of(BeautifulSoup(raw or "", "html.parser"))


def iso_date(v):
    """'2025-08-04T..' or '20250804' -> '2025-08-04'."""
    v = (v or "")[:10]
    return f"{v[:4]}-{v[4:6]}-{v[6:8]}" if re.fullmatch(r"\d{8}", v) else (v or None)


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


def dethumb(url):
    return re.sub(r"_thumb(\.\w+)$", r"\1", url)


def dhash(path, size=16):
    """Perceptual hash: 256 bits of left-to-right brightness gradient. Robust to
    rescaling and recompression, so a thumbnail hashes close to its full-size
    original even though the bytes are completely different."""
    im = Image.open(path).convert("L").resize((size + 1, size), Image.LANCZOS)
    px, bits = im.tobytes(), 0
    for r in range(size):
        row = px[r * (size + 1):(r + 1) * (size + 1)]
        for c in range(size):
            bits = (bits << 1) | (row[c] < row[c + 1])
    return bits


def classify(mime, url):
    mime = (mime or "").split(";")[0].strip().lower()
    if mime in MIME_CLASS:
        return MIME_CLASS[mime], mime
    by_ext = EXT_MIME.get(os.path.splitext(url.split("?")[0])[1].lower())
    return (MIME_CLASS[by_ext], mime or by_ext) if by_ext else (None, mime or None)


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
def list_new(fetcher, want, done_ids, offset=0):
    """Next `want` gallery items not already collected (newest first), after
    skipping the `offset` newest ones."""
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
            if offset > 0:
                offset -= 1
                continue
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
    """NASA's description paragraphs, verbatim. Filtering is the model's job."""
    out = []
    for node in nodes:
        for para in ([node] if node.name == "p" else node.find_all("p")):
            t = text_of(para)
            if t:
                out.append(t)
    return out


FIG_RE = re.compile(r"\bFigure\s+([A-Z0-9]{1,2})\b")
CONTEXT_LABEL_RE = re.compile(r"^\s*context\s+image\s*:?\s*$", re.I)


def split_figure_text(paragraphs):
    """NASA describes each figure in its own paragraph ("Figure C is an annotated
    version..."). Give every figure its own text; everything unattributed stays
    with the main image. A paragraph naming several figures is a link list and
    belongs to none of them."""
    main, per_fig = [], {}
    for para in paragraphs:
        if CONTEXT_LABEL_RE.match(para):      # THEMIS pages label their context-map figure this way
            continue
        labels = set(FIG_RE.findall(para))
        if len(labels) == 1:
            per_fig.setdefault(f"fig{labels.pop()}", []).append(para)
        elif not labels:
            main.append(para)
    return "\n\n".join(main), {k: "\n\n".join(v) for k, v in per_fig.items()}


def new_asset(role, media_class, url, mime, **extra):
    a = dict(role=role, media_class=media_class, filename=os.path.basename(url.split("?")[0]),
             source_url=url, mime_type=mime, bytes=None, sha256=None, width=None, height=None,
             caption=None, local_path=None, note=None,
             fig_label=None, fallback_urls=[], is_thumbnail=False)
    a.update(extra)
    return a


FIG_LABEL_RE = re.compile(r"_(fig[A-Za-z0-9]{1,2})", re.I)


def read_figures(nodes, known):
    """Figures embedded in the description, absent from the download list.

    Each is a thumbnail linked to a full-size file. Many of those full-size links
    are dead (they 301 to a landing page), so we try the full-size first and keep
    the thumbnail as the fallback."""
    out, seen = [], set()
    for node in nodes:
        for img in ([node] if node.name == "img" else node.find_all("img")):
            thumb = original_url(img.get("src") or "")
            if "assets.science.nasa.gov" not in thumb:
                continue
            anchor = img.find_parent("a")
            full = original_url(anchor.get("href", "")) if anchor else ""
            if os.path.splitext(full)[1].lower() not in EXT_MIME:
                full = ""
            # NASA often links the thumbnail to itself; the real file is usually the
            # same name without "_thumb", so try that before settling for the thumb.
            tries = [u for u in (full, dethumb(thumb), thumb) if u and "_thumb" not in u]
            tries += [thumb]
            url, rest = tries[0], tries[1:]
            label = FIG_LABEL_RE.search(os.path.basename(thumb))
            key = ("fig" + label.group(1)[3:].upper()) if label else os.path.basename(url)
            if key in seen or os.path.basename(url) in known:
                continue
            seen.add(key)
            media_class, mime = classify(None, url)
            if not media_class:
                continue
            out.append(new_asset("figure", media_class, url, mime,
                                 fig_label=key if label else None,
                                 fallback_urls=rest))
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
    paras = read_description(nodes)
    main_text, figure_text = split_figure_text(paras)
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
        "date": iso_date(acf.get("image_addition_date") or post.get("date")),
        "credit": (re.sub(r"^credits?\s*:\s*", "", text_of(credits), flags=re.I)
                   if credits else None) or None,
        "license": LICENSE,
        "alt_text": ((post.get("featured_image") or {}).get("alt") or "").strip() or None,
        "raw_text": "\n\n".join(paras),
        "main_text": main_text,
        "figure_text": figure_text,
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
    urls = candidates(asset["source_url"])
    for extra in asset.get("fallback_urls") or []:
        urls += candidates(extra)
    resp = served = err = None
    for url in urls:
        try:
            r = fetcher.stream(url)
        except Exception as exc:
            err = exc
            continue
        ct = (r.headers.get("Content-Type") or "").split(";")[0].strip().lower()
        if ct.startswith("text/"):
            # NASA's dead figure links 301 to a landing page; that HTML is not the file
            r.close()
            err = f"{url} served {ct}, not media"
            continue
        resp, served = r, ct
        asset["source_url"] = url
        asset["is_thumbnail"] = "_thumb" in os.path.basename(url).lower()
        break
    if resp is None:
        asset["note"] = f"request failed: {err}"
        return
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
def image_type_rule(item):
    """Allowed image_types for the item's instrument (sorted list), or None when no
    rule applies. Used only to cross-check the model."""
    best = None
    for name in item["instrument"]:
        low = name.lower()
        for frag, types, spec in INSTRUMENT_RULES:
            if frag in low and (best is None or spec > best[1]):
                best = (types, spec)
    return sorted(best[0]) if best else None


# =========================== LLM ANNOTATION =========================
def _jpeg(im):
    im.thumbnail((VISION_MAX_PX, VISION_MAX_PX))
    buf = io.BytesIO()
    im.convert("RGB").save(buf, "JPEG", quality=85)
    return buf.getvalue()


def unit_images(rec, root):
    """Images sent to Gemini for this unit: [(bytes, seconds_or_None), ...].
    Image/GIF -> the (first) frame; video -> VIDEO_FRAMES frames sampled evenly
    with ffmpeg; anything unreadable -> []."""
    if not rec["asset"]["local_path"]:
        return []
    path = root.parent / rec["asset"]["local_path"]
    if rec["media_class"] in ("image", "animation"):
        try:
            return [(_jpeg(Image.open(path)), None)]
        except Exception:
            return []
    if rec["media_class"] != "video" or not VIDEO_FRAMES:
        return []
    try:
        dur = float(subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration",
             "-of", "csv=p=0", str(path)], capture_output=True, text=True, timeout=60).stdout)
    except Exception:
        return []
    out = []
    for i in range(VIDEO_FRAMES):
        t = round(dur * (i + 0.5) / VIDEO_FRAMES, 2)
        try:
            raw = subprocess.run(
                ["ffmpeg", "-v", "error", "-ss", str(t), "-i", str(path), "-frames:v", "1",
                 "-f", "image2pipe", "-vcodec", "mjpeg", "-q:v", "4", "-"],
                capture_output=True, timeout=120).stdout
            if raw:
                out.append((_jpeg(Image.open(io.BytesIO(raw))), t))
        except Exception:
            continue
    return out


_LLM_LAST = [0.0]


def throttle_llm():
    """Paces Gemini calls. Free tier allows 15 req/min (needs LLM_DELAY=4.2)."""
    time.sleep(max(0.0, LLM_DELAY - (time.monotonic() - _LLM_LAST[0])))
    _LLM_LAST[0] = time.monotonic()


def _schema():
    """Pydantic schema for Claude structured output (closed object)."""
    sc = prompts.Annotation.model_json_schema()
    sc["additionalProperties"] = False
    sc.pop("title", None); sc.pop("description", None)
    return sc


def annotate(client, rec, images):
    user = prompts.build_user_prompt(rec, n_images=len(images))
    if IS_CLAUDE:
        import base64
        content = [{"type": "image", "source": {"type": "base64", "media_type": "image/jpeg",
                                                 "data": base64.standard_b64encode(b).decode()}}
                   for b, _t in images]
        content.append({"type": "text", "text": user})
        resp = client.messages.create(
            model=CLAUDE_MODEL, max_tokens=4096,
            system=[{"type": "text", "text": prompts.SYSTEM, "cache_control": {"type": "ephemeral"}}],
            messages=[{"role": "user", "content": content}],
            output_config={"effort": CLAUDE_EFFORT,
                           "format": {"type": "json_schema", "schema": _schema()}})
        if resp.stop_reason == "refusal":
            raise RuntimeError(f"refusal: {getattr(resp.stop_details, 'category', None)}")
        llm = json.loads(next(b.text for b in resp.content if b.type == "text"))
        llm["_model"] = resp.model
        u = resp.usage
        llm["_usage"] = {"in": u.input_tokens, "cache_read": u.cache_read_input_tokens,
                         "cache_write": u.cache_creation_input_tokens, "out": u.output_tokens}
    else:
        from google.genai import types
        parts = [types.Part.from_bytes(data=b, mime_type="image/jpeg") for b, _t in images]
        parts.append(user)
        resp = client.models.generate_content(
            model=MODEL, contents=parts,
            config=types.GenerateContentConfig(
                system_instruction=prompts.SYSTEM,
                response_mime_type="application/json",
                response_schema=prompts.Annotation,
                temperature=TEMPERATURE, seed=SEED,
                thinking_config=types.ThinkingConfig(thinking_budget=THINKING_BUDGET)))
        llm = json.loads(resp.text)
    # reconstruct from NASA's own paragraphs: verbatim by construction
    paras = prompts.paragraphs_of(rec)
    keep = [i for i in llm["keep_paragraphs"] if 1 <= i <= len(paras)]
    description = "\n\n".join(paras[i - 1] for i in sorted(set(keep)))
    if not description and not rec.get("fig_label"):
        description = rec["description"]
    return {
        "description": description,
        "image_type": llm["image_type"],
        "geology_terms": llm["geology_terms"],
        "sol": llm["sol"],
        "lmst": llm["lmst"],
        "acquisition_date": llm["acquisition_date"],
        **({"frames_sampled": [t for _b, t in images]} if rec["media_class"] == "video" else {}),
        **({"usage": llm["_usage"]} if "_usage" in llm else {}),
        "model": llm.get("_model") or (CLAUDE_MODEL if IS_CLAUDE else MODEL),
        "annotated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


def parent_description(root, pia):
    """Filtered description of the page's main unit, read back from disk
    (image first, then animation/video) for figures annotated in a later run."""
    for uid, cls in ((pia, "image"), (f"{pia}__animation", "animation"), (f"{pia}__video", "video")):
        p = item_dir(root, cls, uid) / f"{uid}{VLM_SUFFIX}"
        if p.exists():
            return json.loads(p.read_text(encoding="utf-8")).get("description") or ""
    return ""


# =============================== UNITS ==============================
def drop_duplicate_thumbs(item):
    """A figure that is only available as a thumbnail is often just a smaller copy
    of the main image (an "uncropped version", or an annotated one whose labels are
    illegible at thumbnail size). Keep the high-quality original and drop the
    thumbnail; a thumbnail showing genuinely different content is kept."""
    mains = {}
    for a in item["assets"]:
        if a["role"] == "download" and a["local_path"]:
            best = mains.get(a["media_class"])
            if best is None or (a["bytes"] or 0) > (best["bytes"] or 0):
                mains[a["media_class"]] = a
    hashes = {}
    for a in item["assets"]:
        if a["local_path"] and a["media_class"] in ("image", "animation"):
            try:
                hashes[id(a)] = dhash(a["local_path"])
            except Exception:
                pass
    for a in item["assets"]:
        main = mains.get(a["media_class"])
        if (a["role"] != "figure" or not a["is_thumbnail"] or not a["local_path"]
                or main is None or id(a) not in hashes or id(main) not in hashes):
            continue
        dist = bin(hashes[id(a)] ^ hashes[id(main)]).count("1")
        a["dup_distance"] = dist
        if dist <= DUP_MAX_DIST:
            Path(a["local_path"]).unlink(missing_ok=True)
            a["local_path"] = None
            a["note"] = f"dropped: thumbnail duplicate of {main['filename']} (distance {dist})"
            item.setdefault("dropped_duplicates", []).append(
                {"filename": a["filename"], "fig_label": a["fig_label"],
                 "distance": dist, "duplicate_of": main["filename"]})


def build_units(item):
    """One unit per distinct image. Each gets its own folder, its own slice of
    NASA's description, and its own annotation.

      main download  -> PIA26644          (best file of each media class)
      each figure    -> PIA26644_figA     (NASA's own figure label)
    """
    main_text, fig_text = item["main_text"], item["figure_text"]
    units, by_class = [], {}
    for a in item["assets"]:
        if not a["local_path"]:
            continue
        if a["role"] == "download":
            by_class.setdefault(a["media_class"], []).append(a)
        else:
            label = a["fig_label"] or safe_name(os.path.splitext(a["filename"])[0])
            # a figure with no sentence of its own gets "" here; its final
            # description is then the parent's filtered caption alone
            units.append({"unit_id": f"{item['pia_id']}_{label}", "fig_label": label,
                          "asset": a, "description": fig_text.get(label, ""),
                          "parent_description": main_text})
    for media_class, group in by_class.items():
        best = max(group, key=lambda a: a["bytes"] or 0)
        uid = item["pia_id"] if media_class == "image" else f"{item['pia_id']}__{media_class}"
        units.append({"unit_id": uid, "fig_label": None,
                      "asset": best, "description": main_text})
    return units


def unit_record(item, unit):
    """Self-contained sidecar: shared item metadata + this unit's image and text."""
    rec = {k: v for k, v in item.items()
           if k not in ("assets", "main_text", "figure_text")}
    rec.pop("dropped_duplicates", None) if unit["fig_label"] else None
    rec.update(unit_id=unit["unit_id"], fig_label=unit["fig_label"],
               media_class=unit["asset"]["media_class"], description=unit["description"],
               parent_description=unit.get("parent_description"),
               asset=unit["asset"])
    return rec


# ============================== OUTPUT ==============================
def item_dir(root, media_class, pia):
    return root / media_class / pia


def build_records(root):
    """One record per unit folder. Rebuilt from sidecars every run."""
    records = []
    for media_class in CLASSES:
        for path in sorted((root / media_class).glob("*/*.json")):
            if path.name.endswith(VLM_SUFFIX):
                continue
            rec = json.loads(path.read_text(encoding="utf-8"))
            ann_path = path.with_name(f"{rec['unit_id']}{VLM_SUFFIX}")
            ann = json.loads(ann_path.read_text(encoding="utf-8")) if ann_path.exists() else {}
            it_rule = image_type_rule(rec)   # recomputed, so rule edits apply
            out = {
                "record_id": rec["unit_id"], "pia_id": rec["pia_id"],
                "fig_label": rec["fig_label"],
                "media_path": rec["asset"]["local_path"], "media_class": rec["media_class"],
                "mime_type": rec["asset"]["mime_type"],
                "is_thumbnail": rec["asset"]["is_thumbnail"],
                "dup_distance": rec["asset"].get("dup_distance"),
                # scraped ground truth
                "url": rec["url"], "date": rec["date"], "credit": rec["credit"],
                "title": rec["title"], "mission": rec["mission"],
                "spacecraft": rec["spacecraft"], "instrument": rec["instrument"],
                "keywords": rec["keywords"], "raw_description": rec["description"],
                "license": rec["license"],
                "image_type_rule": it_rule,
                # vlm
                "description": ann.get("description"),
                "figure_text": ann.get("figure_text"),
                "frames_sampled": ann.get("frames_sampled"),
                "image_type": ann.get("image_type"),
                "geology_terms": ann.get("geology_terms"),
                "sol": ann.get("sol"), "lmst": ann.get("lmst"),
                "acquisition_date": ann.get("acquisition_date"),
                "annotator_model": ann.get("model"),
                "annotated_at": ann.get("annotated_at"),
            }
            agree = {}
            if ann and it_rule:
                agree["image_type"] = ann["image_type"] in it_rule
            out["agreement"] = agree
            out["needs_review"] = (not ann) or (False in agree.values())
            records.append(out)
    records.sort(key=lambda r: r["record_id"])
    (root / "records.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records), encoding="utf-8")
    return records


VLM_SUFFIX = "_VLM.json"


def upload(root, since):
    """Copy files written since `since` (this run) to cloud storage with rclone; never deletes
    remote. --no-check-dest: never list or probe the remote (Box resolves a folder by scanning
    its parent, so every remote lookup in a 14K-entry folder is expensive: a full traversal took
    80 min/chunk, --no-traverse 250 min); files are simply (re)uploaded. run_all.sh does one full
    reconciling copy at the very end. Local media are pruned only inside the same window."""
    if not UPLOAD:
        return
    print(f"\nUploading to {UPLOAD} ...")
    r = subprocess.run(["rclone", "copy", str(root), UPLOAD, "--transfers", "8", "--checkers", "8",
                        "--exclude", "_tmp/**", "--max-age", f"{int(time.time() - since) + 300}s",
                        "--no-check-dest", "--stats-one-line", "--stats", "60s"])
    if r.returncode:
        print(f"  ! upload failed (rclone exit {r.returncode}); local files kept")
        return
    print("  upload ok")
    if PRUNE_LOCAL_MEDIA:
        n = 0
        for c in CLASSES:
            for f in (root / c).glob("*/*"):
                if f.suffix != ".json" and f.stat().st_mtime >= since - 300:
                    f.unlink(); n += 1
        print(f"  pruned {n} local media files")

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
        dest = root / "_tmp" / pia / safe_name(asset["filename"])
        fetch_file(fetcher, asset, dest)
        if dest.exists():
            asset["local_path"] = str(dest)

    drop_duplicate_thumbs(item)
    written = []
    for unit in build_units(item):
        asset, uid = unit["asset"], unit["unit_id"]
        folder = item_dir(root, asset["media_class"], uid)
        folder.mkdir(parents=True, exist_ok=True)
        ext = MIME_EXT.get(asset["mime_type"]) or os.path.splitext(asset["filename"])[1].lower()
        final = folder / f"{uid}{ext}"
        Path(asset["local_path"]).replace(final)          # one image per folder
        asset["local_path"] = str(final.relative_to(root.parent))
        rec = unit_record(item, unit)
        (folder / f"{uid}.json").write_text(
            json.dumps(rec, indent=2, ensure_ascii=False), encoding="utf-8")
        written.append(rec)

    tmp = root / "_tmp" / pia                              # drop unused originals (e.g. tifs)
    if tmp.exists():
        for leftover in tmp.iterdir():
            leftover.unlink()
        tmp.rmdir()
    mark_done(root, item["post_id"], pia)
    return item, written


def make_client():
    if PROVIDER == "foundry":
        from anthropic import AnthropicFoundry
        return AnthropicFoundry(api_key=FOUNDRY_API_KEY, base_url=FOUNDRY_ENDPOINT)
    if PROVIDER == "claude":
        import anthropic
        return anthropic.Anthropic(api_key=CLAUDE_API_KEY)
    from google import genai
    return genai.Client(api_key=API_KEY)


def main():
    t0 = time.time()
    root = (ROOT / OUT).resolve()
    for c in CLASSES:
        (root / c).mkdir(parents=True, exist_ok=True)

    fetcher = Fetcher()
    done = load_done(root)
    print(f"Already collected: {len(done)}. Looking for {WEBPAGES} new item(s)...")
    entries = list_new(fetcher, WEBPAGES, set(done), LIST_OFFSET) if WEBPAGES else []
    print(f"  found {len(entries)}")

    items, failures = [], []
    lock = threading.Lock()

    def run(entry):
        try:
            item, units = process(fetcher, entry, root)
            with lock:
                items.extend(units)
                extra = f"  (+{len(units) - 1} more)" if len(units) > 1 else ""
                print(f"  scraped {item['pia_id']:12} {item['title'][:46]}{extra}")
        except Exception as exc:
            with lock:
                failures.append((entry.get("permalink"), repr(exc)))

    with concurrent.futures.ThreadPoolExecutor(max_workers=WORKERS) as pool:
        list(pool.map(run, entries))

    # ---- annotation ----
    # REANNOTATE: everything on disk. Otherwise this run's units plus any older
    # unit whose annotation failed last time (no _VLM.json yet).
    on_disk = [json.loads(p.read_text(encoding="utf-8"))
               for c in CLASSES for p in sorted((root / c).glob("*/*.json"))
               if not p.name.endswith(VLM_SUFFIX)]
    if REANNOTATE:
        items = on_disk
    else:
        seen = {r["unit_id"] for r in items}
        items += [r for r in on_disk if r["unit_id"] not in seen
                  and not (item_dir(root, r["media_class"], r["unit_id"])
                           / f"{r['unit_id']}{VLM_SUFFIX}").exists()]
    # main images before their figures: a figure's description is prefixed with
    # its parent's filtered description so the pair carries the page's context
    items.sort(key=lambda r: (r["fig_label"] is not None, r["unit_id"]))
    parent_desc = {}

    annotated = ann_failed = 0
    if ANNOTATE and items:
        key = {"claude": CLAUDE_API_KEY, "foundry": FOUNDRY_API_KEY}.get(PROVIDER, API_KEY)
        if not key:
            print(f"\n! No API key for PROVIDER={PROVIDER} in .env. Skipping annotation.")
        else:
            client = make_client()
            mode = "image + text" if USE_VISION else "text only"
            print(f"\nAnnotating {len(items)} item(s) with "
                  f"{CLAUDE_MODEL if IS_CLAUDE else MODEL} ({mode})...")
            for rec in items:
                uid = rec["unit_id"]
                out = item_dir(root, rec["media_class"], uid) / f"{uid}{VLM_SUFFIX}"
                if not REANNOTATE and out.exists():
                    continue
                try:
                    img = unit_images(rec, root) if USE_VISION else []
                    for attempt in range(4):
                        try:
                            throttle_llm()
                            ann = annotate(client, rec, img)
                            break
                        except Exception as exc:
                            transient = re.search(r"\b(429|500|502|503|504)\b|disconnect|timed? ?out|"
                                                  r"connection|reset by peer", str(exc), re.I)
                            if re.search(r"credit balance|billing|Error code: 40[123]\b", str(exc)):
                                # credit gone / key dead: stop the whole run (run_all.sh watches for this
                                # line); nothing is uploaded or pruned, so the unlabelled units keep their
                                # media and are labelled by the next run once the key works again.
                                print(f"\n! STOPPING: {PROVIDER} credit/auth error: {str(exc)[:160]}", flush=True)
                                raise SystemExit(3)
                            if attempt == 3 or not transient:
                                raise          # 401/402/403 etc. will not fix themselves
                            # a 429 tells us how long to wait; otherwise back off
                            m = re.search(r"retry in ([\d.]+)s", str(exc))
                            time.sleep(float(m.group(1)) + 1 if m else 15 * (attempt + 1))
                    if rec["fig_label"]:
                        ann["figure_text"] = ann["description"]      # the figure's own sentence(s)
                        parent = parent_desc.get(rec["pia_id"]) or parent_description(root, rec["pia_id"])
                        ann["description"] = "\n\n".join(t for t in (parent, ann["figure_text"]) if t)
                    elif rec["media_class"] == "image" or rec["pia_id"] not in parent_desc:
                        parent_desc[rec["pia_id"]] = ann["description"]
                    out.write_text(json.dumps(ann, indent=2, ensure_ascii=False), encoding="utf-8")
                    annotated += 1
                    print(f"  annotated {uid:22} {ann['image_type']:18} "
                          f"sol={str(ann['sol']):>6} lmst={str(ann['lmst']):>9}")
                except Exception as exc:
                    ann_failed += 1
                    print(f"  ! {uid}: {type(exc).__name__} {str(exc)[:120]}")

    records = build_records(root)
    media = sum(f.stat().st_size for c in CLASSES
                for f in (root / c).glob("*/*") if f.suffix != ".json")
    print("\n=== summary ===")
    print(f"  images this run  : {len(items)}   failed items: {len(failures)}")
    print(f"  annotated        : {annotated}    failed: {ann_failed}")
    print(f"  total collected  : {len(load_done(root))}")
    print(f"  records.jsonl    : {len(records)} images  (needs_review: "
          f"{sum(1 for r in records if r['needs_review'])})")
    print(f"  media on disk    : {media / 1e6:.0f} MB")
    for url, err in failures[:5]:
        print(f"  FAILED {url}: {err}")
    upload(root, t0)


if __name__ == "__main__":
    main()
