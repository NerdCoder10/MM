# SoundMatch

Type a song you love and get 3–15 songs that share its **rhythm, beat, tempo, key, mood, voice, tone and genre**. Then rate the results 👍 / 👎 and SoundMatch adjusts to your taste.

## Run it

```bash
pip install -r requirements.txt
uvicorn soundmatch.server:app --port 8000
```

Open http://localhost:8000. The first start downloads the song catalog (20 MB) and trains the language model, which takes about 3 minutes. Later starts take a few seconds. Analysing audio files needs `ffmpeg` installed.

## What it does

| Piece | File | What it does |
|---|---|---|
| Audio analyser | `soundmatch/analyzer.py` | Listens to raw audio. **Rhythm:** tempo, beat strength and regularity, pulse clarity, onset density, meter, swing. **Pitch:** key and mode, key confidence, melody centre and range, pitch steadiness. **Voice:** vocal presence (foreground/background separation), voiced fraction. **Tone:** MFCC timbre, brightness, noisiness, spectral contrast, harmonic vs. percussive balance, bass weight. **Energy:** loudness, dynamic range, energy curve. |
| Calibration | `soundmatch/calibration.py` | Learns to translate those raw measurements into the catalog's descriptors (energy, valence, danceability…). It was trained on 614 songs whose descriptors are known. See `data/calibration_report.json` for accuracy per descriptor. |
| Catalog | `soundmatch/catalog.py` | 78,029 songs in 114 genres from the open [Spotify Tracks Dataset](https://huggingface.co/datasets/maharshipandya/spotify-tracks-dataset) (BSD licence), cleaned and de-duplicated. |
| Language / scene | `soundmatch/scene.py` | Infers each song's language or regional scene (K-pop, Hindi/Punjabi, Latin, Brazilian…), so English rock doesn't return Turkish rock just because it sounds alike. |
| Recommender | `soundmatch/recommender.py` | Scores every song on sound, genre affinity, tempo (half/double time aware), language scene, harmonic key compatibility (Camelot wheel), meter and popularity tier. Then it re-ranks for variety: one song per artist, no other versions of your song, no near-duplicates. Each result says *why* it matched. |
| Website | `web/`, `soundmatch/server.py` | Search with autocomplete. Blend up to 5 seed songs. Controls for count (3–15), variety, popularity and other-artists-only. Cover art and 30 s previews. 👍/👎 refinement. For songs not in the catalog, analyse the preview by name or upload an audio file. |

## Accuracy

`python scripts/evaluate.py` compares SoundMatch with plain nearest neighbours on the raw descriptors, over 300 random seed songs (top 10 each):

| | baseline | SoundMatch |
|---|---|---|
| results sharing the seed's genre | 10% | **98%** |
| results in the same language/scene | 55% | **95%** |
| results at a matching tempo | 79% | **85%** |
| distinct artists in 10 results | 9.6 | **10** |

The baseline stays slightly closer on raw energy and mood, because it ignores everything else. SoundMatch trades a little of that closeness for the right genre and language.

**What no system can do:** guarantee that you'll like *every* result. Taste depends on lyrics, memories, and artists you already know, and audio doesn't capture those. Three things get you closest: add 2–5 songs you love as seeds, rate results with 👍/👎, and press **Refine**.

## API

- `GET /api/search?q=` searches the catalog
- `POST /api/recommend` takes `{seeds: [track_id], liked, disliked, count, per_artist, include_seed_artist, popularity, allow_explicit, diversity}`
- `POST /api/analyze/by-name` takes `{title, artist, count}` and analyses the song's 30 s preview
- `POST /api/analyze/upload` takes a multipart `file` and `count`
- `GET /api/media?title=&artist=` returns cover art and a preview URL

## Maintenance

```bash
python scripts/collect_calibration.py --per-genre 6   # gather more training audio (~20 min)
python scripts/train_calibration.py                   # retrain the audio → descriptor models
python scripts/evaluate.py                            # quality check
python -m pytest tests
```
