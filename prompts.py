"""Prompts + label schema for Gemini annotation.

This is the file to edit when tuning annotation quality. scrape.py imports from
here and does not contain any prompt text of its own.
"""
from typing import List, Literal

from pydantic import BaseModel

# ============================== TAXONOMIES ==============================
SPACECRAFT_CLASSES = ["rover", "orbiter", "helicopter", "flyby", "lander", "concept", "unknown"]

IMAGE_TYPES = [
    "surface_landscape",   # rover view of terrain / outcrops
    "rock_closeup",        # macro of a rock or target
    "microscopic",         # grain-scale
    "telescopic_rmi",      # ChemCam / SuperCam remote micro-imager
    "rover_selfie",        # rover body in frame
    "rover_diagnostics",   # hardware / instrument check
    "orbital_image",       # nadir view from orbit
    "orbital_map",         # annotated map, traverse route
    "radargram",           # subsurface radar profile
    "thermal",             # IR / thermal imaging
    "spectrum_chart",      # plots, spectra, graphs
    "artist_concept",      # illustration, not real data
    "astronomy",           # sky, moons, sun, transits
    "other",
]

IMAGE_TYPE_DEFS = {
    "surface_landscape": "view across terrain from the surface; terrain is the subject",
    "rock_closeup":      "one rock or target filling the frame, hand-lens scale",
    "microscopic":       "grain-scale imaging or an element/mineral map over a small patch",
    "telescopic_rmi":    "remote micro-imager 'spyglass' frame or mosaic of a distant target",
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
class QAPair(BaseModel):
    q: str
    a: str


class Annotation(BaseModel):
    """What Gemini must return. Enums are enforced by the API, so the model
    physically cannot invent a category outside these lists."""
    spacecraft_class: Literal[tuple(SPACECRAFT_CLASSES)]      # type: ignore[valid-type]
    image_type: Literal[tuple(IMAGE_TYPES)]                   # type: ignore[valid-type]
    clean_caption: str
    geology_terms: List[Literal[tuple(GEOLOGY_TERMS)]]        # type: ignore[valid-type]
    other_terms: List[str]
    qa_pairs: List[QAPair]
    visual_notes: str      # what the image added beyond the text ("" if text-only)


# =============================== PROMPTS ===============================
_SHARED_RULES = """\
You label NASA Mars Photojournal records for a vision-language training dataset.

Hard rules:
1. The NASA caption text is AUTHORITATIVE for facts: dates, locations, instrument
   names, mission claims, scientific interpretation. Never contradict it.
2. Never state a fact that neither the text nor the image supports. Fabricated
   detail teaches the model being trained to hallucinate.
3. Do not invent QUANTITIES. Angular coverage ("360-degree", "wide-angle"), image
   counts, distances, sizes, dates and sol numbers may only be stated if the text
   gives them or they are legible in the image. An image being wide is not
   evidence that it is a full panorama. When unsure, describe without the number.
4. qa_pairs must be answerable from the text and image you were given. Do not ask
   about things you cannot verify.
5. clean_caption: 1-2 sentences on what this image SHOWS. Strip mission history,
   JPL/Caltech credit lines, and "for more information" boilerplate.
6. geology_terms: only terms from the controlled list that are actually supported.
   Include a term when it is named in the text - including inside a parenthetical
   gloss, e.g. "vivianite (hydrated iron phosphate)" supports "phosphate" - or when
   it is unambiguously identifiable in the image. Do NOT add a term merely because
   it is chemically or thematically related to something mentioned. Anything else you observed goes in other_terms. When in doubt,
   leave it out.
7. image_type precedence. Some categories describe the IMAGING MODALITY
   (telescopic_rmi, microscopic, radargram, thermal, spectrum_chart,
   orbital_image, orbital_map); the rest describe the SCENE (surface_landscape,
   rock_closeup, rover_selfie, rover_diagnostics, astronomy).
   - When both could apply, the MODALITY category wins: a telescopic mosaic of
     distant terrain is telescopic_rmi, not surface_landscape.
   - Choosing among scene categories, go by what dominates the frame. If rover
     hardware fills much of the image it is rover_diagnostics or rover_selfie,
     not a landscape, even though terrain is visible behind it.
8. Before you answer, re-read every geology_term and every factual claim you are
   about to make and point yourself at the exact evidence - the phrase in the text,
   or the thing in the image. Drop anything you cannot point to. It is always
   better to return fewer, certain labels than more, plausible ones.
9. spacecraft_class describes HOW THE IMAGE WAS PRODUCED, not what it depicts.
   Any illustration, rendering, simulation, diagram or cutaway is "concept" - even
   when a real, named spacecraft is drawn inside it. Use rover / orbiter / lander /
   helicopter / flyby only for real data actually returned by that vehicle."""

SYSTEM_TEXT_ONLY = _SHARED_RULES + """

You are given ONLY TEXT. You cannot see the image.
- Do NOT describe colours, spatial layout, counts, or shapes. You have no basis
  for them. Describe only what the caption states.
- Leave visual_notes as an empty string."""

SYSTEM_WITH_IMAGE = _SHARED_RULES + """

You are given the IMAGE plus its caption.
- Use the text for facts; use the image for visual attributes (composition,
  texture, what is in frame, relative scale).
- Be careful with colour. Mars imagery is published in raw, white-balanced, and
  false-colour versions, so the same scene appears rust-orange in one release and
  grey-blue in another. Only mention colour when it matters scientifically, and
  never infer the real sky or terrain colour from a processed image.
- If the image contradicts the text, trust the text and say so in visual_notes.
- visual_notes: one short line on what the image told you that the text did not.
  This is your audit trail for whether vision was worth the cost."""


def build_user_prompt(item: dict, has_image: bool) -> str:
    """Assemble the per-record user message."""
    facts = {
        "title": item.get("title"),
        "mission": item.get("mission"),
        "spacecraft": item.get("spacecraft"),
        "instrument": item.get("instrument"),
        "target": item.get("target"),
        "keywords": item.get("keywords"),
        "alt_text": item.get("alt_text"),
        "media_kinds": sorted({a["media_class"] for a in item.get("assets", [])
                               if a.get("local_path")}),
    }
    lines = ["image_type options:"]
    lines += [f"  {k}: {v}" for k, v in IMAGE_TYPE_DEFS.items()]
    lines += [
        "",
        "Controlled geology vocabulary (geology_terms must come from this list):",
        ", ".join(GEOLOGY_TERMS),
        "",
        "NASA metadata:",
    ]
    lines += [f"  {k}: {v}" for k, v in facts.items() if v]
    lines += [
        "",
        "NASA caption (authoritative):",
        item.get("description_clean") or item.get("raw_text") or "(none)",
        "",
        ("The image above is the primary still for this record."
         if has_image else "No image was provided; work from the text alone."),
        "",
        "Return the structured annotation. Give 3-5 qa_pairs.",
    ]
    return "\n".join(lines)
