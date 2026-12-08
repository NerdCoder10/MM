# SoundMatch

Type a song you love, or describe a vibe, and get 3–15 songs that share its **rhythm, beat, tempo, key, mood, voice, tone and genre**. Then rate the results 👍 / 👎 and SoundMatch adjusts to your taste.

## Run it

```bash
pip install -r requirements.txt
uvicorn soundmatch.server:app --port 8000
```

Open http://localhost:8000. The first start downloads the song catalog (20 MB) and trains the language model, which takes about 3 minutes. Later starts take a few seconds. Analysing audio files needs `ffmpeg` installed.

**Deep listening and vibe search** (recommended) need a neural audio model, about 1 GB with CPU-only PyTorch:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-deep.txt
python scripts/warm_deep_cache.py --top 3000   # optional: makes first searches fast
```

**Docker** (everything included):

```bash
docker build -t soundmatch .                # add --build-arg DEEP=0 for a light image without deep listening
docker run -p 8000:8000 -v soundmatch-cache:/app/data/deep_cache soundmatch
```

## What it does

| Piece | File | What it does |
|---|---|---|
| Audio analyser | `soundmatch/analyzer.py` | Listens to raw audio. **Rhythm:** tempo, beat strength and regularity, pulse clarity, onset density, meter, swing. **Pitch:** key and mode, melody centre and range, pitch steadiness. **Voice:** vocal presence, voiced fraction. **Tone:** MFCC timbre, brightness, noisiness, spectral contrast, harmonic vs. percussive balance, bass weight. **Energy:** loudness, dynamic range, energy curve. |
| Deep listening | `soundmatch/deep.py` | A neural network trained on audio paired with descriptions ([CLAP](https://huggingface.co/laion/clap-htsat-unfused)). It turns a song into an embedding that captures voice, instruments, production and mood. The best candidates are re-ranked by how they actually sound next to your song. Embeddings are cached, so each song is processed once. |
| Vibe search | `soundmatch/vibe.py` | Turns a description ("90s grunge with angry vocals") into genres, energy, mood, tempo and so on, shortlists songs, then ranks them by how well their audio matches your words. |
| Calibration | `soundmatch/calibration.py` | Translates raw audio measurements into the catalog's descriptors (energy, valence, danceability…). It was trained on 614 songs. See `data/calibration_report.json`. |
| Catalog | `soundmatch/catalog.py` | 78,029 songs in 114 genres from the open [Spotify Tracks Dataset](https://huggingface.co/datasets/maharshipandya/spotify-tracks-dataset) (BSD licence). |
| Language / scene | `soundmatch/scene.py` | Infers each song's language or regional scene from titles, artist names and genres. The "Same language only" filter (on by default) uses it. |
| Recommender | `soundmatch/recommender.py` | Scores every song on sound, genre affinity, tempo (half/double time aware), language, harmonic key compatibility (Camelot wheel), meter and popularity tier. It then re-ranks for variety: one song per artist, no other versions of your song, no near-duplicates, and no Christmas, children's or comedy tracks unless your song is one. Each result says *why* it matched. |
| Website | `web/`, `soundmatch/server.py` | Song search with autocomplete. Blend up to 5 seed songs, or describe a vibe. Filters, cover art and 30 s previews. 👍/👎 refinement, saved liked songs, shareable links, copy list / CSV export and Open in Spotify. For songs not in the catalog, analyse the preview by name or upload an audio file. |

## Accuracy

`python scripts/evaluate.py` compares SoundMatch with plain nearest neighbours on the raw descriptors, over 300 random seed songs (top 10 each):

| | baseline | SoundMatch | + same language |
|---|---|---|---|
| results sharing the seed's genre | 10% | **98%** | 97% |
| results in the same language/scene | 55% | 96% | **99%** |
| results at a matching tempo | 79% | **85%** | 84% |
| distinct artists in 10 results | 9.6 | **10** | **10** |

Deep listening isn't in this table, because it needs audio for every candidate. In spot checks it removed out-of-place picks; for example, Nirvana now returns Stone Temple Pilots and Weezer instead of a Spanish-language rock song.

**What no system can do:** guarantee that you'll like *every* result. Taste depends on lyrics, memories, and artists you already know, and audio doesn't capture those. Three things get you closest: add 2–5 songs you love as seeds, keep deep listening on, and rate results with 👍/👎, then press **Refine**.

## API

- `GET /api/search?q=` searches the catalog. `GET /api/track/{id}` returns one song.
- `POST /api/recommend` takes `{seeds: [track_id], liked, disliked, exclude, count, per_artist, include_seed_artist, popularity, allow_explicit, diversity, same_language, deep}`
- `POST /api/vibe` takes `{text, count, …filters}`
- `POST /api/analyze/by-name` takes `{title, artist, count, deep}` and analyses the song's 30 s preview
- `POST /api/analyze/upload` takes a multipart `file`, `count` and `deep_listen`
- `GET /api/media?title=&artist=` returns cover art and a preview URL
- `GET /api/about` returns catalog size, calibration accuracy and whether deep listening is available

Settings (environment variables): `SOUNDMATCH_DEEP=0` turns off deep listening. `SOUNDMATCH_HEAVY_SLOTS` sets how many audio analyses run at once (default 2).

## Maintenance

```bash
python scripts/collect_calibration.py --per-genre 6   # gather more training audio (~20 min)
python scripts/train_calibration.py                   # retrain the audio → descriptor models
python scripts/warm_deep_cache.py --top 3000          # pre-compute deep-listening embeddings
python scripts/evaluate.py                            # quality check
python -m pytest tests
```
