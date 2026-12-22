import cv2
import numpy as np
from pathlib import Path
import json
from PIL import Image
import copy



baseDir = targetDir = Path("/storage/cedar/cedar0/cedarp-mono6-0/ai4mars2/PDF_Image_Caption_Pairs")


def divideImage(imgPath, captions):

    files = []

    img = cv2.imread(imgPath)
    fileName = Path(imgPath).stem
    fileExt = Path(imgPath).suffix.lstrip(".")
    fileParent = Path(imgPath).parent


    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape

    # A row/column is "gutter" if nearly all its pixels are dark.
    DARK = 40          # pixel <= this is considered black-ish
    FRAC = 0.98        # fraction of the line that must be dark to count as gutter

    row_std = gray.std(axis=1)      # variation across each row
    col_std = gray.std(axis=0)      # variation down each column

    row_is_gutter = row_std < 15    # low variation = flat line = gutter
    col_is_gutter = col_std < 15# one bool per column

    def content_spans(is_gutter, min_size=40):
        """Return (start, end) ranges of contiguous non-gutter lines."""
        spans, start = [], None
        for i, gut in enumerate(is_gutter):
            if not gut and start is None:
                start = i
            elif gut and start is not None:
                if i - start >= min_size:
                    spans.append((start, i))
                start = None
        if start is not None and len(is_gutter) - start >= min_size:
            spans.append((start, len(is_gutter)))
        return spans

    row_spans = content_spans(row_is_gutter) 
    col_spans = content_spans(col_is_gutter) 

    count = 0
    for (y0, y1) in row_spans:
        for (x0, x1) in col_spans:
            panel = img[y0:y1, x0:x1]
            finalFileName = f"{fileName}_{captions[count]["label"]}"
            files.append(f"{finalFileName}.{fileExt}")
            cv2.imwrite(f"{fileParent}/{finalFileName}.{fileExt}", panel)
            count += 1

    return files
       
for jsonFile in baseDir.rglob("*.json"):
    with open(jsonFile, "r", encoding="utf-8") as f:
        data = json.load(f)

        if data.get("multipleImages"):
            files = divideImage(data.get("sourceImgPath"), data.get("subFigures"))

            for file in files:
                name = Path(file).stem.split("_")[-1]

                newData = copy.deepcopy(data)

                matchingLabel = ""
                matchingCaption = ""

                for figures in data.get("subFigures", []):
                    if figures["label"] == name:
                        matchingLabel = figures["label"]
                        matchingCaption = figures["caption"]
                        matchingDesc = figures["description"]
                        break

                newData["subFigures"] = [{"label": matchingLabel, "caption": matchingCaption, "description":matchingDesc}]
                newData["multipleImages"] = False
                

                newPath = jsonFile.parent / f"{file.split(".")[0]}.json"
                with open(newPath, "w", encoding="utf-8") as f:
                    json.dump(newData, f, indent=4, ensure_ascii=False)