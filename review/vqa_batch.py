#!/usr/bin/env python
"""Print the caption, labels and keyword-based colour-scheme guess for items [10*N, 10*N+10) of sample.html
(used while writing the in-session annotations in review/vqa_annotations/)."""
import json, re, sys, pathlib

SAMPLE = pathlib.Path(__file__).resolve().parents[2] / "sample.html"   # ~/Desktop/GT/PRL/sample.html
PAT = {
    "nature": r"natural[- ]colou?r|true[- ]colou?r|approximate(ly)? true|naturalistic",
    "enhanced": r"enhanced[- ]colou?r|colou?r[- ]enhanced|colou?rs? (has|have) been (enhanced|stretched|exaggerated)|exaggerated colou?r|contrast[- ]stretch",
    "false": r"false[- ]colou?r",
    "black-white": r"black[- ]and[- ]white|black & white|monochrome",
    "gray": r"gr[ae]y[- ]?scale",
    "anaglyph": r"anaglyph|red[- ](blue|green|cyan) glasses|3[- ]?d glasses",
}
WB = r"white[- ]balanc|adjusted to (match|approximate|show)|lighting conditions[^.]*on earth|earth[- ]like lighting|as (if|though) (it|they) were on earth"


def items():
    h = SAMPLE.read_text(encoding="utf8")
    return json.loads(h[h.index("const D=") + 8:h.index(";const N=")])["items"]


def scheme_hits(text):
    found = [k for k, p in PAT.items() if re.search(p, text or "", re.I)]
    if re.search(WB, text or "", re.I): found.append("(white-balanced)")
    return found


if __name__ == "__main__":
    its = items()
    if sys.argv[1] == "ids":
        for i in range(0, 100, 10): print(i // 10, " ".join(x["id"] for x in its[i:i + 10]))
        sys.exit()
    n = int(sys.argv[1])
    for k, it in enumerate(its[n * 10:n * 10 + 10], n * 10 + 1):
        v, s = it["vlm"], it["scraped"]
        print(f"### {k}. {it['id']} [{it['group']}] {s.get('title')} | type={v['image_type']} | terms={v['geology_terms']}")
        print(f"    scheme kw: desc={scheme_hits(v['description'])} fig={scheme_hits(v.get('figure_text'))}")
        if v.get("figure_text"): print(f"    FIGTEXT: {v['figure_text'][:300]}")
        full = re.sub(r"\s+", " ", v["description"] or "")
        if "--colors" not in sys.argv: print("    DESC:", full[:900])
        cs = [x.strip() for x in re.split(r"(?<=[.!?])\s+", full) if re.search(r"colou?r|white|black|gr[ae]y|stereo|3-?d|filter|nanomet|infrared|as (if|though)|human eye", x, re.I)]
        tail = [x for x in cs if x not in full[:900]] if "--colors" not in sys.argv else cs
        for x in tail: print("    COLOR:", x[:400])
