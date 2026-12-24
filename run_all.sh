#!/bin/zsh
# Unattended full-gallery run: scrape+label WEBPAGES pages per chunk, upload after each chunk,
# repeat until the gallery is exhausted (a chunk that finds 0 new items ends the loop).
cd "$(dirname "$0")"
while true; do
  .venv/bin/python scrape.py 2>&1 | grep -vE "blake2|hashlib|Traceback|File \"|globals|return __get|raise ValueError|^\s*\^+$|ERROR:root|unsupported|WARNING:google" | tee -a run_all.log | tee last_chunk.log >/dev/null
  grep -q "STOPPING:" last_chunk.log && { echo "=== run stopped on API error $(date) ===" | tee -a run_all.log; exit 3; }
  grep -q "found 0$" last_chunk.log && break
done
# per-chunk uploads copy only that run's files (--max-age --no-traverse); one full reconciling copy at the end
rclone copy data_llm box:Mars-Photojournal --exclude "_tmp/**" --transfers 4 --checkers 8 --stats-one-line --stats 60s 2>&1 | tee -a run_all.log
echo "=== full run finished $(date) ===" | tee -a run_all.log
