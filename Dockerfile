FROM python:3.12-slim

RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg libsndfile1 \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app

COPY requirements.txt requirements-deep.txt ./
ARG DEEP=1
RUN pip install --no-cache-dir -r requirements.txt \
 && if [ "$DEEP" = "1" ]; then \
      pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
      && pip install --no-cache-dir "transformers>=4.45"; \
    fi

COPY soundmatch soundmatch
COPY web web
COPY scripts scripts
COPY data data

# Build the catalog and language model at image build time so the
# container starts in seconds. With DEEP=1 also fetch the audio and speech models.
# data/fingerprints (Identify's index, built with scripts/build_fingerprints.py)
# is copied in when present.
RUN python -c "from soundmatch.catalog import load_catalog; from soundmatch.recommender import Recommender; Recommender(load_catalog())" \
 && if [ "$DEEP" = "1" ]; then python -c "from soundmatch import deep, lyrics_heard; deep.embed_text(['warm up']); lyrics_heard.warm()"; fi

ENV SOUNDMATCH_DEEP=$DEEP
EXPOSE 8000
CMD ["uvicorn", "soundmatch.server:app", "--host", "0.0.0.0", "--port", "8000"]
