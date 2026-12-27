FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_ROOT_USER_ACTION=ignore

# System libraries the Python packages need when imported:
#   libsndfile1 -> soundfile, libportaudio2 -> sounddevice, espeak-ng -> Kokoro's pronunciation fallback
RUN apt-get update \
    && apt-get install -y --no-install-recommends libsndfile1 libportaudio2 espeak-ng \
    && rm -rf /var/lib/apt/lists/*

RUN useradd --create-home --uid 1000 app
WORKDIR /app

# 1) Python packages: exact versions from the working Mac venv (constraints.txt)
COPY requirements.txt constraints.txt ./
# CPU-only PyTorch first. The default Linux ARM wheel on PyPI drags in several GB of NVIDIA CUDA
# libraries that are useless in Docker on a Mac; with torch already installed, pip skips them.
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install --default-timeout=120 --retries 10 $(grep -i '^torch==' constraints.txt) \
    --index-url https://download.pytorch.org/whl/cpu

# The cache mount keeps downloaded wheels between attempts, so a network timeout never
# restarts the multi-gigabyte downloads from zero.
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install --default-timeout=120 --retries 10 -r requirements.txt -c constraints.txt

# 2) Models: only the four this agent uses, downloaded once at build time
#    (not the 15 GB laptop cache, which holds models from other projects)
USER app
ENV HF_HOME=/home/app/hf
RUN python -c "from huggingface_hub import snapshot_download as d; [d(r) for r in ('Systran/faster-whisper-small','hexgrad/Kokoro-82M','sentence-transformers/all-MiniLM-L6-v2','cross-encoder/ms-marco-MiniLM-L-6-v2')]"

# Kokoro's English text front-end (misaki) needs spaCy's small English model. It is not on PyPI,
# so it is fetched here, AFTER the slow model-download layer so that layer stays cached.
USER root
RUN python -m spacy download en_core_web_sm
USER app

# 3) Application code last: it changes often, so the slow layers above stay cached
COPY --chown=app:app app ./app
RUN LIVEKIT_URL=ws://unused LIVEKIT_API_KEY=unused LIVEKIT_API_SECRET=unused \
    python -m app.voice.livekit_agent download-files

ENV LLM_PROVIDER=local \
    VOICE_MODE=1
CMD ["python", "-m", "app.voice.livekit_agent", "start"]
