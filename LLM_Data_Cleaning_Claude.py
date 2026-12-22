import os
import re
from dotenv import load_dotenv
from pathlib import Path
import json
from datetime import datetime
from typing import List, Optional, Literal
from pydantic import BaseModel
import time
import anthropic
from anthropic import AnthropicFoundry
import base64
import fitz



load_dotenv(Path(__file__).parent / ".env")


endpoint = "https://mono6-de00030634-aif.services.ai.azure.com/anthropic"
deployment_name = "mono6-de00030634-claude-haiku-5-5"

client = AnthropicFoundry(
    api_key=os.environ["ANTHROPIC_FOUNDRY_API_KEY"],
    resource="mono6-de00030634-aif"
)

targetDir = Path("/storage/cedar/cedar0/cedarp-mono6-0/ai4mars2/PDF_Image_Caption_Pairs")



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


GEOLOGY_TERMS = [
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

class questions(BaseModel):
    type: Literal["MCQ", "FR"]
    question: str
    options: Optional[List[str]] = None
    answer: str
    evidence: str

    
class SubFigure(BaseModel):
    label: str         
    caption: str  
    description: str
    qa_pairs: List[questions]


class ImageAnnotation(BaseModel):
    paperName: str
    subFigures: List[SubFigure]
    keep: bool
    image_type: str       # type: ignore[valid-type]
    locationName: Optional[str]
    geologyTerms: List[str] # type: ignore[valid-type]
    otherTerms: List[str]
    instrument: Optional[str]
    dateCreated: Optional[str] = None
    totalCost: Optional[float] = None
    multipleImages: bool


annotation_schema = ImageAnnotation.model_json_schema()

tools = [{
    "name": "save_annotation",
    "description": "Record the structured annotation for this figure.",
    "input_schema": annotation_schema,
}]

SYSTEM_PROMPT = f"""\
You are an expert planetary geologist labeling NASA Mars documents for a \
vision-language training dataset. You are given a PDF that is a research paper on a topic pertaining to Mars; it contains images/figures, captions, and body text referencing those images/figures. \
You are also provided with images extracted from that research paper.
The PDF and images are your ONLY sources — there is no external metadata.

Your job: Match each image to the PDF. Produce one annotation per image, merging the caption with the \
paragraphs that reference that image. The caption must be word for word what caption says plus what all the body paragraph referencing that figure/image says. No truncation, no paraphrasing, no additions.


Hard rules:

1. The document is your only source of facts. Extract paperName, instrument, and \
locationName from the caption and body text. If the document does not state a \
field, return null for it — do NOT infer it from the image or from general \
knowledge of Mars missions. A plausible guess is a hallucination here.

2. VERBATIM, NOT PARAPHRASED. Quote the source wording; do \
not reword, summarize, or add facts. You are stitching existing text together. Do correct any spelling mistakes or line breaks.

3. Never state a fact the text does not support. Do not invent quantities — \
distances, sizes, sol numbers, dates, image counts — unless the text gives them.

4. KEEP RULE — does keep=true. The test is whether the image is REAL imagery of \
Mars (surface, or an orbital/rover photograph), regardless of anything drawn on \
top of it. Annotations over a real photo — arrows, labels, scale bars, boxes, \
outlined features, traverse routes, grids — do NOT disqualify it. If a genuine \
Mars image is underneath the markup, keep=true.

   Set keep=false ONLY when the figure has no real Mars imagery as its base: \
pure graphs, plots, spectra, charts, tables, standalone maps or schematic \
diagrams with no photographic layer, artist concepts, renderings, and \
simulations. When a figure is a composite (e.g. a photo panel beside a chart \
panel), keep=true if any panel is real Mars imagery.

   When unsure whether markup sits on top of a real image or the whole thing is \
synthetic, look for a photographic base layer (texture, noise, natural lighting, \
terrain detail). If it's there, keep=true. Still return every figure with its \
correct keep value so image numbering stays aligned with the PDF.

5. geologyTerms: use ONLY exact entries from the controlled list: {GEOLOGY_TERMS}

And only when named in the \
text (including inside a parenthetical gloss) or unambiguously visible in the image. A term that \
is close but not an exact list entry (e.g. "veinlet" when the list has "vein", or a plural/variant \
form) does NOT belong in geologyTerms — put it in other_terms instead. Do not add a term merely \
because it is related to something mentioned. Everything that is not an exact list match goes in \
other_terms. When in doubt, leave it out.


6. image_type: use ONLY exact entries from the controlled list: {IMAGE_TYPES}

Pick the single best match for what the image shows. If nothing fits well, use "other".

"""


USER_PROMPT = """\
You are given ONE image extracted from a Mars research paper (the full paper PDF is in context).
Identify which figure in the paper this image is, then return a single ImageAnnotation for it.
Work only from the paper and the image — no outside knowledge.

Top-level fields:

- paperName: the title of the paper, verbatim.

- multipleImages: true if this figure is composed of more than one distinct image panel;
  false if it is a single image. Panels may be lettered (a, b, c / A, B, C), arranged in a
  grid, placed side by side with visible dividers, or separated by gaps. Judge by whether
  separate images are composited together, NOT by whether letters are present: a grid of
  unlabeled images is multipleImages=true, and a single image that merely contains a letter,
  inset, or scale label is not automatically true.

- keep: true if the image is real Martian imagery (surface, orbital, or rover photograph),
  regardless of arrows, labels, scale bars, or other markup drawn on top. false only if there
  is no real Mars imagery as its base — e.g. a pure chart, plot, spectrum, table, schematic
  diagram, artist concept, or a journal logo. For a composite, keep=true if any panel is real
  Mars imagery. When keep=false, you may leave the subFigure caption and description empty.

- instrument: the instrument used to capture the image, ONLY if the document states it;
  otherwise null. Do not infer it from the image or from general mission knowledge.

- locationName: the location shown, ONLY if the document states it; otherwise null.

- subFigures: a list with one entry per sub-part of the figure.
  - If the figure has lettered sub-parts (a, b, c / A, B, C), use those exact letters
    as labels, one entry per letter.
  - If the figure has NO lettered sub-parts and multipleImages is false (a single image),
    return ONE entry whose label is the figure's own label (e.g. "Figure 3") and whose
    caption is the full figure caption.
  - If the figure has NO lettered sub-parts but multipleImages is true (an unlabeled grid
    or set of panels), create one entry per visible panel. Label them "panel-1", "panel-2",
    ... in reading order (left to right, top to bottom). For each panel's caption, use only
    the portion of the figure caption that describes that panel if the caption clearly
    separates them; if the caption does not distinguish the panels, put the full figure
    caption on the first panel and leave the others' caption empty. Each entry has:

    - label: the sub-part letter ("a", "b", "c" ...), or the figure's label (e.g. "Figure 1")
      if there are no sub-parts.

    - caption: that sub-part's caption text, verbatim from the paper. Correct line breaks and
      obvious OCR spacing only; do not reword, summarize, or add anything. Make sure the final text
      does not contain any line breaks (/n) or any quotation marks - just plain english.

    - description: the BODY text elsewhere in the paper that references this figure or sub-part
      by its label (every sentence or paragraph citing "Fig. 1", "Figure 1", "Figure 1a", etc.),
      verbatim, gathered from anywhere in the document — including sections far from the figure.
      Do NOT put caption text here; captions belong in the caption field. If no body text
      references it, leave description empty. Make sure the final text
      does not contain any line breaks (/n) or any quotation marks - just plain english.

    - qa_pairs: Return up to 5 question-answer pairs about THIS image: minimum of one with
        type "multiple_choice" (each with 3-4 options, and answer must be exactly one of
        the options) and minimum of one with type "free_response". Each must be self-contained — the
        question carries all its own context and CANNOT refer to "the caption," "the
        figure," "the passage," or "the paper."

        For EACH pair, before writing the answer, first fill `evidence`: copy the exact
        sentence or phrase from the caption or description that the answer is based on,
        verbatim. Then write `answer` using only that evidence. If you cannot point to a
        specific span of the provided text that supports the answer, the question is not
        grounded — discard it and write a different one that is. Do not use outside
        knowledge, and do not answer from general reasoning; every answer must trace to
        the evidence you quoted.

        Vary the questions: some observational (what terrain or features are present),
        some light reasoning that combines what is visible with the caption's stated facts.
        If the image is not terrain, or there is not enough grounded material for a
        question, return an empty list.


Return exactly one ImageAnnotation as structured output."""


imageFiles = []
text = ""


def clean(text):
    if not text:
        return text

    text = text.replace("\n", " ").replace("\r", " ")
    text = text.replace('"', "").replace("“", "").replace("”", "")
    text = re.sub(r"\s+", " ", text).strip() 
    return text

def retry(messages, maxTries = 5):
    for attempt in range(maxTries):
        try:
            return client.messages.create(
                model=deployment_name,
                max_tokens=4096,
                system=SYSTEM_PROMPT,
                tools=tools,
                tool_choice={"type":"tool", "name":"save_annotation"},
                messages=messages
            )
        except anthropic.APIStatusError as e:
            if attempt == maxTries - 1 or e.status_code < 500:
                raise
            wait = 2**attempt
            print(f"  {e.status_code}, retry {attempt+1}/{maxTries} in {wait}s: {file.name}")
            time.sleep(wait)




for folder in targetDir.iterdir():
    if not folder.is_dir():
        continue

    textFile = folder / "fileName.txt"
    if not textFile.exists():
        print(f"SKIP {folder.name}: no fileName.txt")
        continue

    text = textFile.read_text(encoding="utf-8").strip()
    if not Path(text).exists():
        print(f"SKIP {folder.name}: pointer target missing -> {text}")
        continue

    cache = None
    pdf = None
    parts = []

    doc = fitz.open(text)

    for i in range(len(doc)):
        parts.append(f"===PAGE {i+1} ===\n{doc[i].get_text()}")

    paperText = "\n\n".join(parts)

    doc.close()

    try:
 

        imageFiles = []
        for ext in ("*.jpg", "*.jpeg", "*.png"):
            imageFiles.extend(folder.glob(ext))

        for file in imageFiles:
            try:
                pageNum = int(file.stem.split("page")[1])


                suffix = file.suffix.lower()       
                media = "image/png" if suffix == ".png" else "image/jpeg"

                img_base64 = base64.standard_b64encode(file.read_bytes()).decode()

                hint =  (f"The figure in this image is on PAGE {pageNum} of the paper. "
                         f"Body references may appear on other pages too.")

                messages = [{
                    "role":"user",
                    "content":[
                        {"type": "text", "text":f"PAPER TEXT: \n{paperText}", "cache_control":{"type":"ephemeral"}},
                        {"type": "image", "source":{"type":"base64", "media_type":media, "data":img_base64}},
                        {"type":"text", "text":hint+"\n\n"+USER_PROMPT}
                    ]
                }]

                response = retry(messages)

                toolUse = next(b for b in response.content if b.type == "tool_use")
               
                raw = toolUse.input
                raw = raw.get("annotation", raw)

                for key in ("subFigures", "geologyTerms", "otherTerms"):
                    if isinstance(raw.get(key), str):
                        try:
                            raw[key] = json.loads(raw[key])

                        except (json.JSONDecodeError, TypeError):
                            pass

                result = ImageAnnotation.model_validate(raw)

                for sub in result.subFigures:
                    sub.caption = clean(sub.caption)
                    sub.description = clean(sub.description)
                

                data = result.model_dump()
                data["dateCreated"] = datetime.now().isoformat()
                data["sourceImgPath"] = str(file)
                data["paperPath"] = text
                
                out_path = folder / f"{file.stem}.json"
                with open(out_path, "w", encoding="utf-8") as f:
                    json.dump(data, f, ensure_ascii=False, indent=2)

            except Exception as e:
                size = file.stat().st_size if file.exists() else "?"
                print(f"FAILED image {file} (size={size} bytes): {repr(e)}")
                continue
         

    except Exception as e:
        print(f"FOLDER FAILED {folder.name}: {repr(e)}")




#clean up while extracting
#geological processe (erosion by...)
#fractured bedrock - add to geology terms
#aeolian features
#tighten qa pair, no reasoning by itself
#some sort of self-checking
#concise answers
#multiple choice questions
#benchmark method, bert score, etc
#other specialized vlms
#test q and a to ai

#no proper nouns
#caption image mismatch