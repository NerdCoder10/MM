"""Fingerprint the songs on Deezer's charts (worldwide, every genre, every
country's top 100 and recent years' tops) and the top 25 tracks of the 5,000
artists with the most fans, so Identify knows current hits and popular songs.

The server does this by itself once a day; run it by hand for the first,
large batch (about 110,000 songs, several hours; it resumes where it stopped):

    python scripts/update_charts.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from soundmatch import charts  # noqa: E402

if __name__ == "__main__":
    state = charts.refresh(workers=8, log=lambda m: print(m, flush=True), pack=True)
    print(state)
