"""
Mock backend. Streams fake but schema-valid Observations so frontend, fusion and
dashboard people can build TODAY without any real sensor.

Run:   uvicorn mock_emitter:app --port 8000 --reload
WS:    ws://localhost:8000/ws          (one Observation JSON per tick)
REST:  GET  /latest   GET /health   POST /alerts/{id}/confirm|dismiss  (stubs)

Env:   MOCK_TICK_S=1.0  (seconds between observations; real system uses 5)
The scenario loops: calibrating 10s -> calm 20s -> watch 10s -> alert 15s -> calm ...
"""
import asyncio, math, os, random, time
from typing import Set

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware

from schema import Observation, Face, Pose, Audio, Vitals, Fusion, Movement

TICK = float(os.getenv("MOCK_TICK_S", "1.0"))
app = FastAPI(title="HealzU mock emitter")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

clients: Set[WebSocket] = set()
latest: dict = {}
actions: list = []
T0 = time.time()
SCENARIO = [("calibrating", 10), ("calm", 20), ("watch", 10), ("alert", 15)]


def phase(elapsed: float) -> str:
    cycle = sum(d for _, d in SCENARIO)
    e = elapsed % cycle if elapsed >= SCENARIO[0][1] else elapsed
    if elapsed >= SCENARIO[0][1]:
        e = (elapsed - SCENARIO[0][1]) % (cycle - SCENARIO[0][1])
        acc = 0
        for name, d in SCENARIO[1:]:
            acc += d
            if e < acc:
                return name
    return "calibrating"


def make_obs(now: float) -> Observation:
    st = phase(now - T0)
    lvl = {"calibrating": 0.0, "calm": 0.05, "watch": 0.45, "alert": 0.9}[st]
    n = lambda s=0.4: random.gauss(0, s)
    z = lambda k: round(max(0.0, lvl * k + n()), 2)
    calibrating = st == "calibrating"
    face = pose = audio = vitals = fusion = None
    if not calibrating or True:
        score = round(min(100, max(0, lvl * 100 + n(4))), 1)
        contrib = {}
        if lvl > 0.3:
            contrib = {"au4": z(3.5), "au67": z(3.0), "mouth": z(2.0)}
        face = Face(score=score, au4=z(3.5), au67=z(3.0), au910=z(2.0), au43=z(1.0), mouth=z(2.0),
                    head_yaw=round(n(5), 1), brow_lower=round(0.05 + lvl * 0.5, 3),
                    eye_squeeze=round(0.05 + lvl * 0.4, 3),
                    quality=round(min(1, max(0.4, 0.95 + n(0.05))), 2), contributors=contrib)
        pose = Pose(limb_speed_z=z(3), jerk_z=z(2.5), hand_face_z=round(-lvl * 2 + n(), 2),
                    posture_shift_z=z(2), quality=round(min(1, max(0.3, 0.9 + n(0.1))), 2))
        ev = "none" if lvl < 0.3 else random.choice(["moan", "whimper"]) if lvl > 0.6 else "none"
        audio = Audio(event=ev, conf=round(0.5 + lvl * 0.4, 2), level_db=round(-50 + lvl * 25 + n(2), 1))
        base = 74
        vitals = Vitals(bpm=round(base + lvl * 22 + n(1.5), 1), bpm_delta=round(lvl * 22 + n(1.5), 1),
                        spo2=round(97 + n(0.5), 1), temp_c=round(36.7 + lvl * 0.3 + n(0.05), 2),
                        quality=0.9)
    reasons = []
    if st in ("watch", "alert"):
        reasons = [f"brow lowering +{face.au4}σ", f"limb speed +{pose.limb_speed_z}σ"]
        if st == "alert":
            reasons.append(f"audio: {audio.event}, bpm +{vitals.bpm_delta}")
    fusion = Fusion(state=st, score=round(lvl * 100, 1) if not calibrating else 0.0,
                    reasons=reasons, source="mock", confidence=0.5 + lvl * 0.4)
    return Observation(patient_id="demo", t_start=now - TICK, t_end=now, emitted_at=time.time(),
                       latency_ms=round(120 + random.random() * 60, 1), calibrating=calibrating,
                       face=face, pose=pose, audio=audio, vitals=vitals, fusion=fusion)


async def broadcaster():
    global latest
    while True:
        obs = make_obs(time.time())
        latest = obs.model_dump()
        msg = obs.model_dump_json()
        dead = []
        for ws in list(clients):
            try:
                await ws.send_text(msg)
            except Exception:
                dead.append(ws)
        for ws in dead:
            clients.discard(ws)
        await asyncio.sleep(TICK)


@app.on_event("startup")
async def _start():
    asyncio.create_task(broadcaster())


@app.websocket("/ws")
async def ws_endpoint(ws: WebSocket):
    await ws.accept()
    clients.add(ws)
    try:
        while True:
            await ws.receive_text()           # ignore client messages, keep connection open
    except WebSocketDisconnect:
        clients.discard(ws)


@app.get("/health")
def health():
    return {"ok": True, "clients": len(clients), "mock": True}


@app.get("/latest")
def get_latest():
    return latest


@app.post("/alerts/{alert_id}/{action}")
def alert_action(alert_id: str, action: str):
    actions.append({"id": alert_id, "action": action, "t": time.time()})
    return {"ok": True, "logged": len(actions)}
