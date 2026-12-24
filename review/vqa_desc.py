#!/usr/bin/env python
"""Print full, single-line descriptions for items [a, b) of the sample (for writing quote-based questions)."""
import re, sys
from vqa_batch import items
a, b = int(sys.argv[1]), int(sys.argv[2])
for k, it in enumerate(items()[a:b], a + 1):
    d = re.sub(r"\s+", " ", it["vlm"]["description"] or "").strip()
    print(f"### {k}. {it['id']} [{it['vlm']['image_type']}] {it['scraped'].get('title')}\n{d[:2600]}{' …[TRUNCATED]' if len(d) > 2600 else ''}\n")
