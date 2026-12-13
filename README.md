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
```

**Every search is instant** (about 0.1–0.3 s) because deep-listening data for the catalog is computed ahead of time and stored in `data/deep_index.npz` (8-bit embeddings, Deezer ids and cover-art ids). A search is then one matrix product, and cover art needs no API call. The committed index covers the 45,309 most popular songs (41,171 with audio); the rest are processed on demand the first time they are used. To build or extend the index yourself (resumable, most popular songs first; about 2 more hours for the rest of the catalog on 3 CPU cores):

```bash
python scripts/build_deep_index.py               # crawl previews in popularity order, embed them
python scripts/build_deep_index.py --consolidate # merge shards into data/deep_index.npz
```

The server picks up new shards while the crawl runs, so you can use it during the build. A song missing from the index is embedded on demand the first time (a few seconds) and cached.

**"Fans also like" data** comes from Deezer's related artists, which are built from what listeners play together. `data/related_artists.json` covers the 10,000 most popular catalog artists (87% of songs). To refresh or extend it (resumable, about 1.5 hours):

```bash
python scripts/build_related.py --top 10000
python scripts/build_related.py --verify      # drop matches that were a different artist with the same name
```

Artists are matched by name, so `--verify` checks the doubtful ones (genres unlike their related artists'): 125 of 681 turned out to be a namesake and are ignored. The links also fix languages: an artist tagged only "pop" whose fans mostly play Japanese, Korean, Spanish… artists is moved to that language (497 songs, 89 artists, e.g. Aimyon, Stromae, Titãs).

**Docker** (everything included):

```bash
docker build -t soundmatch .                # add --build-arg DEEP=0 for a light image without deep listening
docker run -p 8000:8000 -v soundmatch-cache:/app/data/deep_cache soundmatch   # data/deep_index.npz is baked into the image
```

## What it does

| Piece | File | What it does |
|---|---|---|
| Audio analyser | `soundmatch/analyzer.py` | Listens to raw audio. **Rhythm:** tempo, beat strength and regularity, pulse clarity, onset density, meter, swing. **Pitch:** key and mode, melody centre and range, pitch steadiness. **Voice:** vocal presence, voiced fraction. **Tone:** MFCC timbre, brightness, noisiness, spectral contrast, harmonic vs. percussive balance, bass weight. **Energy:** loudness, dynamic range, energy curve. |
| Deep listening | `soundmatch/deep.py`, `soundmatch/index.py` | A neural network trained on audio paired with descriptions ([CLAP](https://huggingface.co/laion/clap-htsat-unfused), 8-bit quantised for speed). It turns a song into an embedding that captures voice, instruments, production and mood. The top 300 candidates are re-ranked by how they actually sound next to your song; the neural score counts more when tempo and genre also agree, so it can't pull in a song that only shares a texture. Embeddings for the catalog are pre-computed (see above). |
| Vibe search | `soundmatch/vibe.py` | Turns a description ("90s grunge with angry vocals") into genres, energy, mood, tempo and so on, shortlists songs, then ranks them by how well their audio matches your words. |
| Calibration | `soundmatch/calibration.py` | Translates raw audio measurements into the catalog's descriptors (energy, valence, danceability…). It was trained on 614 songs. See `data/calibration_report.json`. |
| Catalog | `soundmatch/catalog.py` | 78,029 songs in 114 genres from the open [Spotify Tracks Dataset](https://huggingface.co/datasets/maharshipandya/spotify-tracks-dataset) (BSD licence). |
| Language / scene | `soundmatch/scene.py` | Infers each song's language or regional scene from titles, artist names and genres. The "Same language only" filter (on by default) uses it. |
| Fans also like | `soundmatch/related.py` | Links between artists whose listeners overlap (Deezer related artists, made symmetric, plus friend-of-a-friend links at a lower weight). A song by an artist that fans of your song's artist also like gets a lift, larger when its genre and sound fit too. |
| Recommender | `soundmatch/recommender.py` | Scores every song on sound, genre affinity, tempo (half/double time aware), language, harmonic key compatibility (Camelot wheel), meter and popularity tier. Origin tags such as "swedish" or "british" count less than style tags, so Robyn gets synth-pop rather than any Swedish song. It then re-ranks for variety: one song per artist, no other versions of your song, no near-duplicates, and no Christmas, children's or comedy tracks unless your song is one. Each result says *why* it matched. |
| Website | `web/`, `soundmatch/server.py` | Song search with autocomplete that also finds songs outside the catalog (newer releases, via Deezer): pick one and SoundMatch listens to its preview. Blend up to 5 seed songs, or describe a vibe. "More like this" on any result starts a new search from it. Filters, cover art and 30 s previews. 👍/👎 refinement, saved liked songs, shareable links, copy list / CSV export and Open in Spotify. For songs not in the catalog, analyse the preview by name or upload an audio file. |

## Identify a song (`/identify`)

The **🎙 Identify a song that's playing** link opens a Shazam-style page in its own tab. Tap the button and hold the phone or laptop near the music (or upload a recording), and it:

1. **Checks the background noise.** It measures how loud the steady noise is, removes mains hum (50/60 Hz) and steady noise such as fans, engines and hiss, and names background sounds (talking, crowd chatter, traffic, rain, a dog…) with a classifier trained on real recordings mixed under real songs.
2. **Matches sound fingerprints**, Shazam-style. Spectrogram peaks are paired into hashes, and the right song is the one where many hashes agree on one time offset. Noise can hide peaks, but it rarely creates pairs that line up with a song, so both the raw and the cleaned recording are matched. The index holds 30 s previews of the whole catalog (40,013 songs) plus the songs on Deezer's charts and the most popular songs of the artists with the most fans (83,237 more, see below): 123,250 songs, about 4,000 hashes per song, 4.5 GB. It is memory-mapped, so it costs little memory.
3. **Finds songs outside the index** in three ways. The neural model shortlists the 40 songs that sound most alike, and their previews are fingerprinted on the spot and kept for next time. It **listens for the words sung**: a speech recogniser (Whisper, run on the server) writes them down and the lyric search looks them up, which works on any part of a song with vocals. Any **words you heard** are used too: a title, an artist, or a line of the lyrics.
4. **Shows every likely song**, each with a confidence, the reason it was picked, a 30 s preview, the **YouTube video** (embedded via youtube-nocookie, loaded only when you ask) and a link to find similar songs.

**Keep listening (auto mode).** Tick *Keep listening: identify every song that plays* and it logs every song in a playlist, a shop or a party, like Shazam's Auto. After each certain match it waits 30 s before listening again (songs last minutes), and 2 s after a miss. The microphone stays open between checks, so the browser asks only once. In a browser test with three songs played back to back under crowd chatter, it named all three, at 5 s, 41 s and 76 s.

Songs it was sure about are kept under **Your recent finds**, in the browser only (nothing is stored on the server), with the same preview, YouTube and similar-songs buttons.

**Search by lyrics.** The page's search box combines the catalog, Deezer (with typos forgiven) and lyric search. Neither the catalog nor Deezer index lyrics, but YouTube's lyric videos do, so the top video titles vote for an artist and title, which is then resolved on Deezer. A single remembered line found the right song in English, Spanish and Hindi/Punjabi tests ("we were both young when i first saw you" → Taylor Swift, Love Story).

To build the fingerprint index (resumable, most popular songs first, about 2 hours for the whole catalog at 6 songs a second, 1.5 GB, not in git) and train the background-sound classifier (about 1 hour):

```bash
python scripts/build_fingerprints.py --min-popularity 0
python scripts/train_noise.py
```

Without the fingerprint index, Identify still works through the neural shortlist and your words, but it finds far fewer songs.

**Accuracy.** `python scripts/evaluate_identify.py --seconds 15` cuts a 15 s clip from 100 indexed songs and mixes in real background recordings: ESC-50 sounds from the fold held out of classifier training, and real voices.

| Background | music 6 dB louder | equally loud | noise 6 dB louder |
|---|---|---|---|
| none | 100% | | |
| one person talking | 99% | 100% | 99% |
| crowd chatter (3–6 voices) | 99% | 96% | 87% |
| street & traffic (engines, horns, sirens, trains) | 100% | 96% | 90% |
| rain & wind | 98% | 95% | 76% |
| household & people (vacuum, clapping, dog…) | 100% | 98% | 92% |
| talking, through a phone-like mic (300–3400 Hz) | 100% | 99% | 100% |

Measured on the 123,250-song index (99 songs, 15 s clips; another release of the same recording counts as right, as the page lists them as one song). The loudest-noise column moves by up to 7 points between samples of songs and noise: on the 85,164-song index it read 93% for crowd and 80% for rain. A separate check found no sign that the larger index causes it: with crowd chatter 6 dB louder than the music, 146 of 150 songs were found, 3 weren't heard well enough, and 1 was beaten by another song. The one clean miss is a song whose other release (single and album) lined up just as well.

**Naming the background sound** (`python scripts/train_noise.py` reports this on held-out sounds and songs): with false alarms on plain music kept at 5%, it names the right one of 37 background sounds in 76% of clips where the noise is louder than the music, 64% where they are about equally loud, and 32% where the music is clearly louder (quiet background sounds are hard to hear under music, and also matter least for matching). A small neural network on top of the neural audio model did 10–20 points better than a linear classifier, and much better than matching the sound against text labels alone (26%).

A song counts as found only when its fingerprint score is clearly above chance: no song that wasn't playing scored that high in tests. With 10 s recordings the numbers are 1–5 points lower. Broadband noise louder than the music (heavy rain, wind on the mic) is the hardest case: it buries the spectral peaks themselves, and a stronger noise gate didn't help. Getting closer to the speaker helps most.

**Answers early, like Shazam.** While it listens, the page sends what it has heard so far after 4, 7 and 10 seconds to a quick fingerprint-only check (`POST /api/identify/quick`, well under a second). As soon as one check is certain (confidence 85% or more), it stops listening and runs the full analysis on what it heard. `python scripts/evaluate_identify.py --early`, 79 indexed songs:

| Background | stopped by 4 s | by 7 s | by 10 s | stopped on the wrong song |
|---|---|---|---|---|
| none | 97% | 100% | 100% | 0 |
| talking, music 6 dB louder | 82% | 95% | 96% | 0 |
| crowd chatter, equally loud | 68% | 84% | 87% | 0 |
| traffic, equally loud | 70% | 81% | 86% | 0 |
| rain & wind, noise 6 dB louder | 38% | 48% | 56% | 0 |

Songs not in the index never stopped a recording early (120 tried; the one exception was a white-noise sleep track matching another white-noise track by the same artist). With crowd chatter as loud as the music, a browser test with a recorded microphone now shows the answer about 5 seconds after tapping, instead of 17.

**Current hits.** The catalog stops at the songs it was built from, so Identify also fingerprints the songs on Deezer's charts: the worldwide chart, one per genre, the top 100 of every country plus recent years' tops (about 7,400 songs), and the top 25 songs of each of the 5,000 artists with the most fans on Deezer (about 110,000 more; `SOUNDMATCH_CHART_ARTISTS` sets how many artists). The artists come from a crawl of Deezer's related-artists links from the charts and genres, refreshed weekly: the catalog's own related-artists list only knew artists near catalog songs, and missed Muse, Kanye West and ROSALÍA. The server refreshes them once a day in the background, adding new entries without a restart (`scripts/update_charts.py` does the first, large batch, about 110,000 songs, several hours, and it resumes where it stopped; `SOUNDMATCH_CHARTS=0` turns it off). New fingerprints are merged into the memory-mapped table in one streamed pass, and the server picks up the repacked table by itself. Before the charts, none of five recent hits tried (Espresso, Birds of a Feather, Flowers, Die With a Smile, A Bar Song) was found through crowd chatter; now all five are, at 99%, in about a second. Coverage, measured on 1,236 popular songs from Deezer searches (rank 500,000 or more): 34% were in the index before the charts, 51% after adding the top songs of 2,000 artists, and 66% (80% of the 563 most popular) with the better artist list, measured when 38,000 of its 70,000 new songs had been added; the server's daily refresh adds the rest. Most songs still missing are album tracks outside their artist's top 25, or by artists with fewer fans.

The charts and the catalog often hold one recording twice (a single and its album, a soundtrack edition). Both line up equally well, which used to read as total doubt; a runner-up that lines up at least half as well as the best match (and far above chance) is now taken as the same recording, and releases of one song are listed once. In checks, 60 of 60 chart songs were found with certainty, and of 90 songs not in the index the only one reported as found was a radio edit of an indexed song.

**Words sung** (`python scripts/evaluate_words.py`): with fingerprints switched off, 51 popular songs, 12 s clips with crowd chatter 6 dB under the music, the words alone put the right song first for 29% of songs with Whisper-small (the default, ~8 s per clip) and 18–20% with Whisper-base (~2 s; `SOUNDMATCH_ASR_MODEL=openai/whisper-base`). It runs only when the fingerprints found nothing, and then it is often the only clue: for a recording from another part of a song, the neural "sounds like" list ranks the right song first only 3% of the time (11% in its top 8; measured with the first and last 12 s of 299 previews against 41,000 other songs), so "Sounds like" mostly offers similar songs, not the song itself. Guessing just the artist that way is no better (right artist first for 6%, in the top 3 for 12%, of 257 songs whose artist has other catalog songs), so it isn't used to narrow the search. Whisper was trained on speech, so on music it sometimes invents stock phrases ("Thank you for watching") or repeats one phrase; both are filtered out before searching. What didn't help: ordering the lyric matches by how much they sound like the recording (+2 points), searching overlapping 7-word windows of the transcript or adding Deezer title search (−2 to 0), and isolating the vocals with Demucs first (17% against 20%, and 3x slower; `SOUNDMATCH_ASR_SEPARATE=1`). The transcription itself is the bottleneck. Those words are then used to confirm, not just guess: the songs they point to (the lyric matches plus Deezer's title search on the start and end of the transcript, 20 at most) are fingerprinted on the spot and matched against the recording, so a song the index never had can still be found for certain when the recording overlaps its preview. On 60 popular songs (crowd chatter, 12 s), this confirmed the right song for 25%, with no wrong confirmations; the right song was among the 20 checked for 27%, so the transcript, not the check, is what limits it. Each song checked this way stays in the index. An answer for a song the fingerprints don't know takes about 5–7 s on a laptop CPU (about 1 s when they do). Whisper's stock lines in other languages (French and Spanish subtitle credits, for example) are filtered as well. `SOUNDMATCH_ASR=0` turns it off.

A silent recording (a muted or blocked microphone) is reported as such instead of being matched.

**Any part of a song, and humming: a recognition service (optional).** The index holds a 30 s preview of each song, so a recording from another part of a song can only be found through its words, and a hummed tune not at all. Services that license whole catalogs fix both, and Identify can use one when the server owner provides credentials (they are paid services; AudD's first 300 requests are free):

- **AudD** (`SOUNDMATCH_AUDD_TOKEN`): whole songs. Tested live: a clip of Redbone's "Come and Get Your Love" that the index didn't have came back as the right song and Deezer id, placed 1:09 into the full song.
- **ACRCloud** (`SOUNDMATCH_ACR_HOST`, `SOUNDMATCH_ACR_KEY`, `SOUNDMATCH_ACR_SECRET`, from an ACRCloud project): whole songs, and hummed or sung tunes when the project includes humming recognition (its documentation describes the humming results but not how to switch them on). Built from ACRCloud's documented request signing and response format and checked against their examples in tests; not tried against the live service, as it has no free test key.

A service is asked only when the fingerprints found nothing, in parallel with listening for words, so it adds little waiting. The loudest 15 s of the recording is sent, and the page says so, and which service, once one is set up. A whole-song answer is shown first as a match; a hummed one as "Fits the tune". Songs they name that have a Deezer preview are fingerprinted, so the index learns them. Without credentials nothing is sent anywhere.

**What it can't do:** a song is matched against its 30 s preview, so a recording from another part of the song is only found by the words sung, its sound (listed as "Sounds like", with previews to check) or your words. Live versions, covers and humming don't fingerprint-match the studio recording. A recognition service (above) removes the first limit, and with ACRCloud's humming recognition the last.

## Accuracy

`python scripts/evaluate.py` compares SoundMatch with plain nearest neighbours on the raw descriptors, over 300 random seed songs (top 10 each; seeds that have audio in the index and a related-artists list):

| | baseline | SoundMatch | + same language | + deep listening | + fans also like | + strict fit (default) |
|---|---|---|---|---|---|---|
| results by an artist the seed's fans also like* | 3% | 17% | 17% | 18% | 46% | **36%** |
| results sharing the seed's style genre | 10% | 96% | 95% | 93% | 90% | **98%** |
| results in the same language/scene | 59% | 97% | 99% | 99% | 99% | **100%** |
| results at a matching tempo (within 8%) | 80% | 86% | 86% | 92% | 60% | **99%** |
| neural sound similarity to the seed | 0.81 | 0.83 | 0.83 | 0.87 | 0.87 | 0.87 |
| distinct artists in 10 results | 9.6 | **10** | **10** | **10** | **10** | **10** |

\* The closest offline stand-in for "someone who likes the seed will like this": Deezer's list of artists related to the seed's artist, which comes from real listening. It is measured hold-out: when ranking, SoundMatch never sees that list, only links from *other* artists. A result outside the list can still be a great pick (the list holds 20 artists, many of them not in the catalog), so 100% is out of reach for this one; treat it as a relative measure.

**Strict fit:** when at least 30 different artists qualify, results come only from songs that share the seed's tempo (within 8%, half/double time allowed), a style genre and its language. If too few qualify, it relaxes tempo first, then genre. This let listener links count four times as much (`FANS_WEIGHT` 2.0): on their own they pulled tempo down to 60%; inside the strict fit, tempo stays at 99%. Results are a little looser on mood (average valence gap 0.15 instead of 0.12). Letting songs by fan-linked artists through strict fit with a wider tempo window traded too much: within 10%, 15%, 20% or any tempo, the fans-also-like share rose from 36% to 37%, 39%, 40% or 43%, while tempo within 8% fell from 99% to 91%, 79%, 73% or 62% (300 seeds). The 8% window stays.

### Songs outside the catalog

`python scripts/evaluate_outside.py` takes 60 catalog songs, analyses their 30 s previews as if they were new releases, and checks the results against what is known about the real song:

| | artist unknown (upload without tags) | + neural genre | artist known (search pick or tagged upload) | same song as a catalog seed |
|---|---|---|---|---|
| results sharing the song's style genre | 14% | 28% | **86%** | 97% |
| results in the same language | 68% | 68% | **90%** | 100% |
| results at a matching tempo | 83% | 84% | **82%** | 98% |
| results by an artist its fans also like | 4% | 7% | 59%† | 34% |
| same artists as the catalog-seed results | 3% | 9% | **40%** | 100% |

Songs picked from the search box always come with an artist, and uploads usually do (read from the file's tags, or typed in the upload form's optional "Artist" field): SoundMatch then fetches the artists that fans of that artist also like and takes genre, language and taste from them: each related artist votes once for genre, narrowed by the genres of the songs the neural model hears as closest (right genre for 83% of test songs, against 73% for a plain vote). Without an artist, genre has to be guessed from the sound alone, which is weak; uploads without tags get the neural guess. † Circular: that list is also the yardstick here.

Tempo for analysed audio uses a flat prior over 40–220 BPM; the beat tracker's default leans towards 120 BPM and agreed with the catalog for only 69% of test previews (now 91%). When Deezer lists a song's BPM (about a third of songs) that is used instead: it agreed with the catalog every time. The remaining tempo misses come from previews whose beat is heard at the wrong ratio (3:2), which strict fit then enforces. Picking between the heard tempo and its 3:2 alternatives using the tempos of related artists' songs, or of the songs that sound most alike, made it worse (65–86% against 86% on 400 previews): those songs' tempos say little about this song's. How clearly the heard tempo wins doesn't predict the misses either, and the 3:2 alternative was right for only 6–12% of them.

Language comes from the related artists' songs plus a text model that reads the title and artist name ("Vou Por Aí" is Portuguese, "Mi gin tonic" Spanish). It is the catalog's own language model, so it may know a catalog artist's name; for a brand-new artist the language figure is likely a few points lower.

### Refine (👍/👎)

`scripts/evaluate_refine.py` simulates a listener on 200 seeds. They 👍 the round-1 results by artists their fans also like and 👎 the rest, then press Refine. It compares the refined list with simply showing the next 10.

| Metric | Round 1 | Next 10 | Refined |
|---|---|---|---|
| Fans also like the artist | 35% | 29% | **34%** |
| Genre match | 97% | 97% | 97% |
| Language match | 100% | 100% | 100% |
| Tempo match | 99% | 97% | 96% |

A 👎 drops that artist's other songs but doesn't push down everything that sounds like it (a penalty on similar sound collapsed tempo to 50%). A 👍 counts as half a seed (`LIKED_WEIGHT`), but tempo, genre and language are still matched to the songs you started from. 👍'd artists' other songs count as fan picks, and an artist that fans of several 👍'd artists like ranks higher with each link.

**What no system can do:** guarantee that you'll like *every* result. Taste depends on lyrics, memories, and artists you already know, and audio doesn't capture those. Three things get you closest: add 2–5 songs you love as seeds, keep deep listening on, and rate results with 👍/👎, then press **Refine**.

## API

- `GET /api/search?q=` searches the catalog. `GET /api/track/{id}` returns one song.
- `POST /api/recommend` takes `{seeds: [track_id], liked, disliked, exclude, count, per_artist, include_seed_artist, popularity, allow_explicit, diversity, same_language, deep}`. Seeds can also be analysed songs outside the catalog (`dz:<Deezer id>` or `up:<file hash>`), so they blend, refine and share like any other.
- `POST /api/vibe` takes `{text, count, …filters}`
- `GET /api/search/outside?q=` finds songs that are not in the catalog (Deezer), each with a `deezer_id`
- `POST /api/analyze/by-name` takes `{title, artist}` or `{deezer_id}`, plus `count`, `deep` and the other filters, and analyses the song's 30 s preview
- `POST /api/analyze/upload` takes a multipart `file`, `count`, `deep_listen` and an optional `artist`
- `GET /api/preview/{track_id}` returns a fresh 30 s preview link (Deezer links expire)
- `GET /api/media?title=&artist=` returns cover art and a preview URL for a song outside the catalog
- `GET /api/about` returns catalog size, calibration accuracy, whether deep listening is available and how much of the catalog the index covers

Settings (environment variables): `SOUNDMATCH_DEEP=0` turns off deep listening. `SOUNDMATCH_HEAVY_SLOTS` sets how many audio analyses run at once (default 2). `SOUNDMATCH_TORCH_THREADS` limits the CPU threads the neural model uses. `SOUNDMATCH_ASR=0` stops Identify listening for sung words, and `SOUNDMATCH_ASR_MODEL` picks the speech model (default `openai/whisper-small`). `SOUNDMATCH_CHARTS=0` stops the daily chart refresh, and `SOUNDMATCH_CHART_ARTISTS` sets how many popular artists' top songs it indexes (default 5,000). `SOUNDMATCH_AUDD_TOKEN`, or `SOUNDMATCH_ACR_HOST` with `SOUNDMATCH_ACR_KEY` and `SOUNDMATCH_ACR_SECRET`, turn on a full-song recognition service (see Identify).

Analysing a song outside the catalog takes about 3 seconds the first time; the result is cached in `data/analysis_cache/`, so asking again takes under 0.1 s.

## Maintenance

```bash
python scripts/collect_calibration.py --per-genre 6   # gather more training audio (~20 min)
python scripts/train_calibration.py                   # retrain the audio → descriptor models
python scripts/build_deep_index.py --consolidate     # extend the deep-listening index
python scripts/evaluate.py                            # quality check
python -m pytest tests
```
