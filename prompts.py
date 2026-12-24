"""Prompt + label schema for Gemini annotation.

The only file to edit when tuning annotation quality. scrape.py holds no prompt
text of its own.

Everything here is VLM-derived and lands in <unit>_VLM.json. Scraped facts
(spacecraft, instrument, credit, url ...) stay in <unit>.json and are never
rewritten by a model.
"""
from typing import List, Literal, Optional

from pydantic import BaseModel

# ============================== TAXONOMIES ==============================
IMAGE_TYPES = [
    "surface_landscape", "rock_closeup", "microscopic", "telescopic_rmi",
    "rover_selfie", "rover_diagnostics", "orbital_image", "orbital_map",
    "radargram", "thermal", "spectrum_chart", "artist_concept", "astronomy", "other",
]

IMAGE_TYPE_DEFS = {
    "surface_landscape": "view across terrain from the surface; terrain is the subject",
    "rock_closeup":      "one rock or target filling the frame, hand-lens scale",
    "microscopic":       "grain-scale imaging or an element/mineral map over a small patch",
    "telescopic_rmi":    "circular 'spyglass' frame from a Remote Micro-Imager (ChemCam/"
                         "SuperCam) ONLY; never a crop of a normal camera mosaic",
    "rover_selfie":      "the rover's own body is the subject",
    "rover_diagnostics": "rover hardware, arm or instrument dominates the frame",
    "orbital_image":     "downward view of the surface taken from orbit",
    "orbital_map":       "map, traverse route or annotated overhead diagram",
    "radargram":         "subsurface radar profile (depth vs distance)",
    "thermal":           "infrared or temperature imaging",
    "spectrum_chart":    "plot with axes: spectra, graphs, quantitative charts",
    "artist_concept":    "illustration, rendering, simulation or cutaway diagram",
    "astronomy":         "sky, sun, moons, transits, objects beyond the surface",
    "other":             "none of the above",
}

GEOLOGY_TERMS = [
    # landforms
    "crater", "dune", "ridge", "butte", "mesa", "cliff", "channel", "valley",
    "alluvial fan", "delta", "yardang", "canyon", "plain", "slope", "escarpment",
    "impact basin", "volcano", "lava flow", "polar cap", "gully",
    # rock and sediment
    "outcrop", "bedrock", "breccia", "conglomerate", "sandstone", "mudstone",
    "layering", "cross-bedding", "vein", "nodule", "concretion", "float rock",
    "boulder", "pebble", "sand", "dust", "regolith", "soil", "fracture",
    "boxwork", "cementation", "clast", "laminae",
    # minerals and chemistry
    "sulfate", "clay", "hematite", "olivine", "silica", "carbonate", "jarosite",
    "gypsum", "sulfur", "iron oxide", "salt", "organic molecules", "phosphate",
    # processes
    "aeolian", "fluvial", "lacustrine", "impact", "erosion", "weathering",
    "sedimentation", "diagenesis", "wind abrasion", "water alteration", "frost",
    # rover-operations context
    "drill hole", "abrasion patch", "sample tube", "rover tracks", "scoop",
]


# =============================== SCHEMA ================================
class Annotation(BaseModel):
    """Enums are enforced by the API, so the model cannot invent a category.

    keep_paragraphs holds paragraph NUMBERS, never the text, so the description
    is NASA's own wording by construction - a model cannot reword, truncate or
    mangle punctuation it never retypes."""
    keep_paragraphs: List[int]                                # 1-based, from the numbered caption
    image_type: Literal[tuple(IMAGE_TYPES)]                   # type: ignore[valid-type]
    geology_terms: List[Literal[tuple(GEOLOGY_TERMS)]]        # type: ignore[valid-type]
    sol: Optional[int]                                        # Martian day, null if unstated
    lmst: Optional[str]                                       # "HH:MM:SS", null if unstated
    acquisition_date: Optional[str]                           # "YYYY-MM-DD" Earth date captured, null if unstated


# =============================== PROMPT ================================
SYSTEM = """\
You label NASA Mars Photojournal records for a vision-language training dataset.

1. keep_paragraphs - The caption is given as numbered paragraphs. Return the
   numbers of the ones to KEEP. You are a filter, not a writer; you never retype
   NASA's text.
   DROP a paragraph when it says nothing about THIS image. That covers:
   - agency/institution credit ("Curiosity was built by NASA's Jet Propulsion
     Laboratory, which is managed by Caltech..."), including statements that only
     say who built or operates an instrument ("WATSON was built by Malin Space
     Science Systems and is operated jointly by MSSS and JPL", "Arizona State
     University leads the operations of Mastcam-Z...") even though they name it;
   - mission/program boilerplate: the mission's general objectives ("A key
     objective for Perseverance's mission on Mars is astrobiology..."), future
     sample-return plans ("Subsequent NASA missions, in cooperation with ESA..."),
     Moon to Mars / Artemis, a spacecraft's launch date and overall goals;
   - "For more about X, visit:" pointers, bare URLs, download links ("High
     resolution version, 54000 x 13200 pixels"), navigation text ("Click here for
     animation", "Click on image for larger version"), bare figure labels
     ("Figure A"), and image-credit lines.
   KEEP every paragraph that describes what the image shows, how and when it was
   taken (dates, sols, times, distances, instrument, processing) or interprets its
   science, and any figure sentence about THIS image. A paragraph that mixes such
   content with boilerplate is KEPT.

2. image_type - exactly one category from the list given below.
   - Categories describing the IMAGING MODALITY (telescopic_rmi, microscopic,
     radargram, thermal, spectrum_chart, orbital_image, orbital_map) beat those
     describing the SCENE (surface_landscape, rock_closeup, rover_selfie,
     rover_diagnostics, astronomy) when both could apply.
   - A modality only counts if the stated instrument actually produces it. A crop
     of a wide-angle camera mosaic is surface_landscape however distant its
     subject, not telescopic_rmi.
   - Among scene categories, go by what dominates the frame: if rover hardware
     fills much of the image it is rover_diagnostics or rover_selfie, not a
     landscape, even with terrain visible behind it. A single rock, core or target
     that fills most of the frame is rock_closeup even when a drill bit or arm
     hardware shows at the edges; many rocks across a scene is surface_landscape.
   - A mosaic stitched from Remote Micro-Imager frames (scalloped circular edges)
     is telescopic_rmi, however wide the final strip.

3. geology_terms - only terms from the controlled vocabulary that the text names
   or the image unambiguously shows. A parenthetical gloss counts ("vivianite
   (hydrated iron phosphate)" supports "phosphate"). Do NOT add a term because it
   is chemically or thematically related to something mentioned. Point yourself at
   the exact evidence for each one and drop what you cannot point to. Fewer
   certain terms beat more plausible ones.
   The evidence must be about THIS image. A word that appears only in mission
   boilerplate ("collect and cache Martian rock and regolith (broken rock and
   dust)"), in a generic aside ("igneous rocks such as lava flows", "SHARAD can
   distinguish rock, sand and ice") or in a non-geological sense ("hard impact" of
   a landing, "volcanic minerals" for the landform term volcano) does not count.

4. sol - the mission sol (Martian day) on which THIS image was acquired, as a
   plain integer. NASA usually writes it as "the 4,661st Martian day, or sol, of
   the mission" -> 4661. Some instrument overlays print it in the image itself
   ("sol=4609"). Return null if neither the text nor the image states one. Never
   compute or estimate a sol from an Earth date. If the caption gives a RANGE or
   LIST of sols for the frames of one mosaic or video ("sols 4451 and 4454", "the
   1,247th, 1,250th, and 1,251st Martian days"), return the FIRST.
   For a FIGURE, the parent page's caption is also given as context. If the
   figure is a version of the same observation (a crop, annotated, colour or
   uncropped version of the main image), inherit the parent's sol. If it is a
   different observation (another date, place or instrument), do not. A context
   image, locator map, base map or other reference product shown beside the main
   image is a different observation: its sol, lmst and acquisition_date are null
   unless its own caption states them.

5. lmst - Local Mean Solar Time of acquisition, as "HH:MM:SS" on a 24-hour clock.
   NASA writes it as "3:55 p.m. local Mars time" -> "15:55:00". Rules:
   - If a RANGE is given ("between 3:55 and 4:51 p.m."), use the START.
   - Only the acquisition time counts. A sunrise, sunset or event time mentioned
     nearby ("the sun finally set at 4:54 p.m.") is NOT the acquisition time.
   - Never use an Earth timestamp, a duration, or a time you inferred from
     shadows or lighting.
   For a FIGURE, inherit the parent's lmst by the same rule as sol.
   Return null if no local Mars time of acquisition is stated.

6. acquisition_date - the Earth date on which THIS image was captured, as
   "YYYY-MM-DD", read literally from the text ("on Sept. 16, 2025" -> "2025-09-16").
   Only a capture/acquisition date counts: NOT a publication date, a results
   announcement, a landing anniversary, the date of an event the image
   illustrates, the rover's position date on a route map ("location as of
   Dec. 4, 2024"), the drive a software rendering or animation depicts, or the
   "as of" date of a composite assembled from images taken over months or years.
   In all those cases return null, and return null for sol by the same logic.
   A range or list of capture dates for one mosaic or video -> the FIRST date.
   For a FIGURE, inherit by the same rule as sol. Never convert between dates and
   sols in either direction. Return null if not stated.

Never contradict the caption: it is authoritative for dates, locations,
instrument names and interpretation. Use the image for visual attributes only.
Mars imagery ships in raw, white-balanced and false-colour versions, so never
infer true sky or terrain colour from a processed image."""


def build_user_prompt(rec: dict, n_images: int = 1) -> str:
    """One message per image. A page with several figures produces several of
    these, each carrying only its own figure's text."""
    facts = {k: rec.get(k) for k in
             ("title", "mission", "spacecraft", "instrument", "target", "keywords")}
    lines = ["image_type options:"]
    lines += [f"  {k}: {v}" for k, v in IMAGE_TYPE_DEFS.items()]
    lines += ["", "geology vocabulary:", ", ".join(GEOLOGY_TERMS), "", "NASA metadata:"]
    lines += [f"  {k}: {v}" for k, v in facts.items() if v]
    lines += [
        "",
        (f"This is figure {rec['fig_label']} of the page - one of several distinct "
         "images. Annotate only this one." if rec.get("fig_label")
         else "This is the page's main image."),
        "",
    ]
    if rec.get("fig_label") and rec.get("parent_description"):
        lines += ["Parent page caption (CONTEXT ONLY - for sol/lmst inheritance, never keep it):",
                  rec["parent_description"], ""]
    if n_images == 0:
        lines += ["NO IMAGE IS ATTACHED (video). Label from the text and metadata only.", ""]
    elif n_images > 1:
        lines += [f"This unit is a video. {n_images} frames sampled evenly through it are "
                  "attached in time order; judge from all of them.", ""]
    lines += ["NASA caption, numbered by paragraph - return the numbers to keep:"]
    lines += [f"  [{i}] {t}" for i, t in enumerate(paragraphs_of(rec), 1)] or ["  (none)"]
    return "\n".join(lines)


def paragraphs_of(rec: dict) -> list:
    return [t for t in (rec.get("description") or "").split("\n\n") if t.strip()]
