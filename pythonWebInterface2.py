import json
from pathlib import Path

import streamlit as st

# ----------------------------------------------------------------------------
# EDIT THIS to point at the folder that holds your paper subfolders.
# Local example:   r"C:\Users\veerg\Downloads\PRL\parsedDocs"
# Cluster example: "/storage/cedar/cedar0/cedarp-mono6-0/ai4mars2/PDF_Image_Caption_Pairs"
DATA_DIR = Path(r"Z:\ai4mars2\trialExtract")
# ----------------------------------------------------------------------------

IMAGE_EXTS = (".jpg", ".jpeg", ".png")
FLAGS_FILE = DATA_DIR / "_review_flags.json"

st.set_page_config(page_title="Mars annotation review", layout="wide")


# ---- flag persistence (so your review marks survive a refresh) --------------
def load_flags() -> dict:
    try:
        return json.loads(FLAGS_FILE.read_text(encoding="utf-8"))
    except Exception:
        return {}


def save_flags(flags: dict) -> None:
    try:
        FLAGS_FILE.write_text(json.dumps(flags, indent=2), encoding="utf-8")
    except Exception as e:
        st.warning(f"Could not save flags: {e}")


# ---- discovery --------------------------------------------------------------
def list_papers() -> list[Path]:
    """Every subfolder that contains at least one annotation JSON."""
    papers = []
    for folder in sorted(DATA_DIR.iterdir()):
        if folder.is_dir() and any(folder.glob("*.json")):
            papers.append(folder)
    return papers


def image_json_pairs(folder: Path) -> list[tuple[Path, Path | None]]:
    """Each image file paired with its same-stem JSON (or None if missing)."""
    pairs = []
    for img in sorted(folder.iterdir()):
        if img.suffix.lower() in IMAGE_EXTS:
            sidecar = img.with_suffix(".json")
            pairs.append((img, sidecar if sidecar.exists() else None))
    return pairs


# ---- rendering one annotation JSON on the right pane ------------------------
def highlight(text: str, color: str = "#fff3cd", text_color: str = "#000000") -> None:
    safe = (text or "").replace("<", "&lt;").replace(">", "&gt;")
    st.markdown(
        f"<div style='background:{color};color:{text_color};padding:10px;"
        f"border-radius:6px;white-space:pre-wrap'>{safe}</div>",
        unsafe_allow_html=True,
    )


def render_annotation(data: dict) -> None:
    keep = data.get("keep")
    st.markdown(f"**keep:** {'✅ true' if keep else '❌ false'}  ·  "
                f"**type:** `{data.get('image_type')}`  ·  "
                f"**multipleImages:** {data.get('multipleImages')}")
    st.markdown(f"**location:** {data.get('locationName')}  ·  "
                f"**instrument:** {data.get('instrument')}")

    subs = data.get("subFigures", [])
    st.markdown(f"**subFigures: {len(subs)}**")
    for i, sub in enumerate(subs):
        st.markdown(f"— **label:** `{sub.get('label')}`")
        st.caption("caption")
        highlight(sub.get("caption", ""))            # the highlighted caption
        if sub.get("description"):
            st.caption("description (body references)")
            highlight(sub.get("description", ""), color="#e2e3f3")
        qa = sub.get("qa_pairs") or []
        if qa:
            st.caption(f"qa_pairs ({len(qa)})")
            for pair in qa:
                st.markdown(f"**Q:** {pair.get('question')}")
                st.markdown(f"**A:** {pair.get('answer')}")

    if data.get("geologyTerms"):
        st.markdown("**geologyTerms:** " + ", ".join(f"`{t}`" for t in data["geologyTerms"]))
    if data.get("otherTerms"):
        st.markdown("**otherTerms:** " + ", ".join(data["otherTerms"]))

    with st.expander("raw JSON"):
        st.json(data)


# ---- main app ---------------------------------------------------------------
if "paper" not in st.session_state:
    st.session_state.paper = None

flags = load_flags()

if not DATA_DIR.exists():
    st.error(f"DATA_DIR does not exist: {DATA_DIR}\nEdit the DATA_DIR line at the top.")
    st.stop()

# ---- tile grid of papers ----
if st.session_state.paper is None:
    st.title("📄 Papers")
    papers = list_papers()
    st.caption(f"{len(papers)} papers in {DATA_DIR}")
    cols = st.columns(3)
    for idx, folder in enumerate(papers):
        pairs = image_json_pairs(folder)
        flagged = sum(1 for img, _ in pairs if flags.get(str(img)))
        label = f"{folder.name[:60]}\n\n{len(pairs)} images"
        if flagged:
            label += f"  ·  🚩 {flagged}"
        if cols[idx % 3].button(label, key=str(folder), use_container_width=True):
            st.session_state.paper = str(folder)
            st.rerun()

# ---- detail view for one paper ----
else:
    folder = Path(st.session_state.paper)
    if st.button("← back to papers"):
        st.session_state.paper = None
        st.rerun()

    st.title(folder.name)
    for img, sidecar in image_json_pairs(folder):
        st.divider()
        left, right = st.columns([1, 1])

        with left:
            st.image(str(img), use_container_width=True)
            st.caption(img.name)
            key = str(img)
            checked = st.checkbox("🚩 flag for review", value=flags.get(key, False), key=key)
            if checked != flags.get(key, False):
                flags[key] = checked
                save_flags(flags)

        with right:
            if sidecar is None:
                st.warning("No JSON for this image.")
            else:
                try:
                    render_annotation(json.loads(sidecar.read_text(encoding="utf-8")))
                except Exception as e:
                    st.error(f"Could not read JSON: {e}")