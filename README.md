# healzu-ml

## Setup (Python 3.11 only)
    python -m venv .venv
    .venv\Scripts\activate          # Mac/Linux: source .venv/bin/activate
    pip install -r requirements.txt
    python scripts/download_models.py
    python scripts/cam_test.py      # or: python scripts/cam_test.py http://<esp32-ip>:81/stream

## Mock backend (frontend/fusion people start here)
    uvicorn mock_emitter:app --port 8000 --reload
    ws://localhost:8000/ws  -> one Observation JSON per second (schema.py)

## Layout
    schema.py        frozen data contract (change only after telling the team)
    source.py        threaded latest-frame reader (webcam index, MJPEG URL, or video file)
    mock_emitter.py  fake Observation stream
    models/          .task files (downloaded, gitignored)
    data/            recorded sessions (tracked)
    scripts/         download_models.py, cam_test.py

## Git rules
- Own your files. Only touch schema.py after a team message.
- git pull before you start, commit small, push often.
