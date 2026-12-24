#!/usr/bin/env python
"""Build the VQA benchmark sample page from sample.html's 100 items + the in-session annotation files.

Per image:
  Q1-Q5  multiple choice, answers derived from the VLM labels. Candidates are fixed lists (image types, and the
         landform / rock-and-sediment / process / water-evidence groups of the geology vocabulary). Terms that are
         true of the place but not identifiable in the frame (review/vqa_annotations/) are left out of the answer.
  Q6     a geology question written in session, answered with an exact quote from the description (review/vqa_q6/).
  scheme_color  from review/vqa_annotations/.
Line breaks inside every scraped / VLM text field are replaced by a space (sample only; data_llm is untouched).
Writes <out>/vqa_sample.html, vqa_sample.jsonl (one row per question), vqa_sample_labels.json,
vqa_sample_choices.json and vqa_sample.zip (those + sample_media/).

  .venv/bin/python review/build_vqa_sample.py --out ~/Desktop/GT/PRL
"""
import argparse, collections, glob, json, pathlib, re, sys, zipfile

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import prompts  # noqa: E402
from review.vqa_batch import items  # noqa: E402

# groups follow the comments of GEOLOGY_TERMS in prompts.py
LAND = ["crater", "dune", "ridge", "butte", "mesa", "cliff", "channel", "valley", "alluvial fan", "delta", "yardang",
        "canyon", "plain", "slope", "escarpment", "impact basin", "volcano", "lava flow", "polar cap", "gully"]
ROCK = ["outcrop", "bedrock", "breccia", "conglomerate", "sandstone", "mudstone", "layering", "cross-bedding", "vein",
        "nodule", "concretion", "float rock", "boulder", "pebble", "sand", "dust", "regolith", "soil", "fracture",
        "boxwork", "cementation", "clast", "laminae"]
PROC = {"aeolian": "aeolian (wind)", "fluvial": "fluvial (flowing water)", "lacustrine": "lacustrine (lake)",
        "impact": "impact", "erosion": "erosion", "weathering": "weathering",
        "sedimentation": "sedimentation (deposition of sediment)", "diagenesis": "diagenesis",
        "wind abrasion": "wind abrasion", "water alteration": "water alteration", "frost": "frost"}
WATER = ["fluvial", "lacustrine", "delta", "channel", "water alteration"]
assert set(LAND) | set(ROCK) | set(PROC) <= set(prompts.GEOLOGY_TERMS)
FALLBACK = "cannot be determined from the image"
TYPES = {k.replace("_", " "): v for k, v in prompts.IMAGE_TYPE_DEFS.items()}

Q = {  # qid: (question, type, candidates, basis)
    "q1": ("What kind of image is this?", "single_choice", list(TYPES), "image_type"),
    "q2": ("What landforms are visible?", "multi_select", LAND, "geology_terms: landforms"),
    "q3": ("What rock or sediment textures are visible?", "multi_select", ROCK, "geology_terms: rock and sediment"),
    "q4": ("Which process most likely formed these features?", "multi_select", list(PROC.values()) + [FALLBACK],
           "geology_terms: processes"),
    "q5": ("Is there evidence of past water here, and what is it?", "multi_select", WATER,
           "geology_terms: fluvial, lacustrine, delta, channel, water alteration"),
}
LABEL_ORIGIN = "label-derived (VLM labels); terms checked against the image in session"
Q6_ORIGIN = "question written in session (claude-fable-5-2); answer is an exact quote from the description"
_T = str.maketrans({"’": "'", "‘": "'", "“": '"', "”": '"', "–": "-", "—": "-"})


def one_line(o):
    """Replace line breaks by a single space in every string of a JSON value."""
    if isinstance(o, str): return re.sub(r"\s*\n+\s*", " ", o).strip()
    if isinstance(o, list): return [one_line(x) for x in o]
    if isinstance(o, dict): return {k: one_line(v) for k, v in o.items()}
    return o


def locate(desc, quote):
    """The span of desc that matches quote, ignoring curly/straight quote and dash differences; None if absent."""
    d = re.sub(r"\s+", " ", desc or "").strip(); q = re.sub(r"\s+", " ", quote).strip().translate(_T)
    i = d.translate(_T).find(q)                       # the translation is 1:1, so indexes line up
    return None if i < 0 else d[i:i + len(q)]


def qa_for(it, a, q6):
    v = it["vlm"]; terms = v.get("geology_terms") or []; ctx = set(a["context_only"]); out = []

    def add(qid, correct, status, dropped=()):
        question, typ, choices, basis = Q[qid]
        out.append({"qid": qid, "question": question, "type": typ, "choices": choices, "correct": list(correct),
                    "answer": ", ".join(correct) if correct else None, "status": status, "basis": basis,
                    "dropped": list(dropped), "origin": LABEL_ORIGIN})

    add("q1", [v["image_type"].replace("_", " ")], "answered")
    for qid, vocab, show in (("q2", LAND, None), ("q3", ROCK, None), ("q4", list(PROC), PROC), ("q5", WATER, None)):
        have = [x for x in terms if x in vocab]
        kept, dropped = [x for x in have if x not in ctx], [x for x in have if x in ctx]
        if kept: add(qid, [show[x] for x in kept] if show else kept, "answered", dropped)
        elif qid == "q4": add(qid, [FALLBACK], "fallback: no process label", dropped)
        else: add(qid, [], "skipped: label terms not identifiable in the frame" if dropped else "skipped: no supporting label", dropped)
    if q6["q"]:
        quote = locate(v["description"], q6["a"])
        assert quote, f"{it['id']}: answer is not a quote from the description: {q6['a'][:60]}"
        out.append({"qid": "q6", "question": q6["q"], "type": "free_text_quote", "choices": None, "correct": [],
                    "answer": quote, "status": "answered", "basis": "description (exact quote)", "dropped": [],
                    "origin": Q6_ORIGIN})
    else:
        out.append({"qid": "q6", "question": None, "type": "free_text_quote", "choices": None, "correct": [],
                    "answer": None, "status": "skipped: " + q6["skip"], "basis": "description (exact quote)",
                    "dropped": [], "origin": Q6_ORIGIN})
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", type=pathlib.Path, required=True); a = ap.parse_args()
    load = lambda pat: {x["id"]: x for f in sorted(glob.glob(str(ROOT / pat))) for x in json.load(open(f))}
    ann, q6 = load("review/vqa_annotations/b*.json"), load("review/vqa_q6/c*.json")
    its = items(); assert len(its) == 100 and all(i["id"] in ann and i["id"] in q6 for i in its)
    rows, labels = [], {}
    for it in its:
        an = ann[it["id"]]
        it["vlm"].pop("usage", None)
        it["scraped"], it["vlm"] = one_line(it["scraped"]), one_line(it["vlm"])
        it["scheme_color"], it["scheme_source"], it["context_only"] = an["scheme_color"], an["scheme_source"], an["context_only"]
        it["qa"] = qa_for(it, an, q6[it["id"]])
        labels[it["id"]] = {"scheme_color": an["scheme_color"], "scheme_source": an["scheme_source"],
                            "context_only_terms": an["context_only"]}
        for q in it["qa"]:
            if q["answer"] is None: continue
            rows.append({"id": f"{it['id']}-{q['qid']}", "record_id": it["id"], "question": q["question"],
                         "question_type": q["type"], "choices": q["choices"], "answer": q["answer"],
                         "correct_choices": q["correct"] or None, "review_status": "pending", "qa_origin": q["origin"],
                         "answer_status": q["status"], "answer_basis": q["basis"],
                         "source_group": it["scraped"]["pia_id"], "image": it["img"]})
    out = a.out
    choices = {"q1": TYPES, **{k: Q[k][2] for k in ("q2", "q3", "q4", "q5")}}
    (out / "vqa_sample.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    (out / "vqa_sample_labels.json").write_text(json.dumps(labels, indent=1, ensure_ascii=False) + "\n")
    (out / "vqa_sample_choices.json").write_text(json.dumps(choices, indent=1, ensure_ascii=False) + "\n")
    data = json.dumps({"items": its, "page": 10, "types": TYPES}, ensure_ascii=False).replace("</", "<\\/")
    assert "\\n" not in data, "a line break survived in the page data"
    (out / "vqa_sample.html").write_text((ROOT / "review/vqa_sample_template.html").read_text().replace("/*DATA*/", data))
    with zipfile.ZipFile(out / "vqa_sample.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for n in ("vqa_sample.html", "vqa_sample.jsonl", "vqa_sample_labels.json", "vqa_sample_choices.json"): z.write(out / n, n)
        for it in its: z.write(out / it["img"], it["img"])
    c = collections.Counter((q["qid"], q["status"].split(":")[0]) for it in its for q in it["qa"])
    print("questions written:", len(rows), "of", 6 * len(its))
    for qid in ("q1", "q2", "q3", "q4", "q5", "q6"): print(" ", qid, {k[1]: n for k, n in sorted(c.items()) if k[0] == qid})
    print(f"zip {(out/'vqa_sample.zip').stat().st_size/1e6:.1f} MB, html {(out/'vqa_sample.html').stat().st_size/1e6:.2f} MB")


if __name__ == "__main__":
    main()
