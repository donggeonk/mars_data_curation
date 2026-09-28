import fitz
import PIL.Image
import io
from pathlib import Path
from reportlab.pdfgen import canvas
from reportlab.lib.pagesizes import letter
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase.pdfmetrics import stringWidth

MARGIN = 50
MAX_IMG_W = 400
MAX_IMG_H = 300
LINE_HEIGHT = 14
CAPTION_FONT = "Helvetica-Oblique"
CAPTION_SIZE = 10
GAP_AFTER_IMG = 20
GAP_AFTER_CAPTION = 30

targetDir = Path(r"C:\Users\veerg\Downloads\PRL\m20 papers")
pdfFiles = targetDir.glob("*.pdf")

page_width, page_height = letter
content_width = page_width - 2 * MARGIN

for file in pdfFiles:

    pdf = fitz.open(file)
    counter = 1

    figureInfo = []

    blocks = pdf[0].get_text("dict")["blocks"]

    potentialTitles = []

    for block in blocks:
        if "lines" not in block:
            continue

        for line in block["lines"]:
            for span in line["spans"]:
                text = span["text"].strip()

                if not text:
                    continue

                x0, x1, y0, y1 = span["bbox"]


                potentialTitles.append({"text": text,
                    "size": span["size"]})

    potentialTitles.sort(key=lambda x: x["size"], reverse=True)
    sizeMax = potentialTitles[0]["size"]
    sizeMin = potentialTitles[1]["size"]
    finalTitles = []

    for titles in potentialTitles:
        if sizeMin <= titles["size"] <= sizeMax:
            finalTitles.append(titles)

    title = " ".join(item["text"] for item in finalTitles)

    folderPathName = fr"C:\Users\veerg\Downloads\PRL\{title}"
    folder_path = Path(folderPathName)
    folder_path.mkdir(parents=True, exist_ok=True)
    c = canvas.Canvas(f"{folderPathName}/{title}.pdf", pagesize=letter)
    

    y = page_height - MARGIN


    def findCaption(img_rect, text_blocks, max_gap = 60):
        best, best_dist = [], float("inf")

        for x0, y0, x1, y1, text, *_ in text_blocks:
            text = text.strip()
            if not text:
                continue
                
            overlaps = x0 < img_rect.x1 and x1 > img_rect.x0 

            overlaps2 = y0 < img_rect.y1 and y1 > img_rect.y0

            if not overlaps and not overlaps2:
                continue

            gap_below = y0 - img_rect.y1
            gap_right = img_rect.x0 - x1

            if overlaps:
                if 0 <= gap_below  <= max_gap and gap_below < best_dist:
                    best.append(text)
                    best_dist = gap_below
            elif overlaps2:
                if 0 <= gap_right <= max_gap and gap_below < best_dist:
                    best.append(text)
                    best_dist = gap_right


        for i,info in enumerate(best):
            if info.split()[0].lower() in ('figure', 'fig.'):
                best = best[i:]
                break

        if len(best)>0:
            if best[0].split()[0].lower() not in ('figure', 'fig.'):
                best = []
        
        return " ".join(best)

    captions = []
    img_data = []


    def findInfo(text):
        for i in range(len(text)):
            if "figure" in text[i][4].lower().strip() or "fig." in text[i][4].lower().strip():
                figureInfo.append(text[i][4])

    for i in range(len(pdf)):
        page = pdf[i]
        img_info = page.get_image_info(xrefs=True)
        text_blocks = [b for b in page.get_text("blocks") if b[6] == 0]

        findInfo(text_blocks)


        for info in img_info:
            img_rect = fitz.Rect(info["bbox"])
            img_width = info["width"]
            img_height = info["height"]
            if img_width < 200 or img_height < 200:
                continue
            caption = findCaption(img_rect, text_blocks)
            if caption == "":
                continue
            captions.append(caption)
            img_xref = info["xref"]
            base_img = pdf.extract_image(img_xref)
            image_data = base_img["image"]
            img = PIL.Image.open(io.BytesIO(image_data))
            extension = base_img["ext"]
            img.save(f"{folderPathName}/image_{counter}.{extension}")
            img_data.append(base_img)
            counter += 1

    def wrap_text(text, font, size, max_width):
        """Break text into lines that fit within max_width."""
        words = text.split()
        lines, current = [], ""
        for word in words:
            trial = f"{current} {word}".strip()
            if stringWidth(trial, font, size) <= max_width:
                current = trial
            else:
                if current:
                    lines.append(current)
                current = word
        if current:
            lines.append(current)
        return lines


    c.setFont(CAPTION_FONT, CAPTION_SIZE)
    for line in wrap_text(" ".join(x["text"] for x in finalTitles), CAPTION_FONT, CAPTION_SIZE, content_width):
        c.drawString(MARGIN, y, line)
        y -= LINE_HEIGHT

    def new_page():
        global y
        c.showPage()
        y = page_height - MARGIN


    for i in range(min(len(img_data), len(captions))):
        # --- image + real display size (never upscale) ---
        img = PIL.Image.open(io.BytesIO(img_data[i]["image"]))
        if img.mode not in ("RGB", "RGBA", "L"):
            img = img.convert("RGB")
        iw, ih = img.size
        scale = min(MAX_IMG_W / iw, MAX_IMG_H / ih, 1.0)
        draw_w, draw_h = iw * scale, ih * scale

        # --- caption, wrapped ---
        caption = (captions[i] or "").strip()
        cap_lines = wrap_text(caption, CAPTION_FONT, CAPTION_SIZE, content_width)

        # --- does the whole block fit? break first if not ---
        block_h = draw_h + GAP_AFTER_IMG + len(cap_lines) * LINE_HEIGHT + GAP_AFTER_CAPTION
        if y - block_h < MARGIN:
            new_page()

        # --- draw image (anchor "sw" = x,y is bottom-left) ---
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        buf.seek(0)
        c.drawImage(ImageReader(buf), MARGIN, y - draw_h,
                    width=draw_w, height=draw_h, anchor="sw")
        y -= draw_h + GAP_AFTER_IMG

        # --- caption right below the image ---
        c.setFont(CAPTION_FONT, CAPTION_SIZE)
        for line in cap_lines:
            c.drawString(MARGIN, y, line)
            y -= LINE_HEIGHT
        y -= GAP_AFTER_CAPTION

    for text in figureInfo:

        lines = wrap_text(text.strip(), CAPTION_FONT, CAPTION_SIZE, content_width)

        # keep each paragraph together: break first if it won't fit
        block_h = len(lines) * LINE_HEIGHT + 10
        if y - block_h < MARGIN:
            new_page()
            c.setFont(CAPTION_FONT, CAPTION_SIZE)   # font resets after showPage()

        for line in lines:
            c.drawString(MARGIN, y, line)
            y -= LINE_HEIGHT
        y -= 10   # gap between paragraphs

    c.save()