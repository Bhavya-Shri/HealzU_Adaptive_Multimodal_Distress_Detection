"""
HealzU data contract. FROZEN after Phase 0.
Every module (face, pose, audio, vitals, fusion, frontend) speaks this JSON.
Changing a field = message the team first, bump SCHEMA_VERSION.

Rules:
- All times are EPOCH SECONDS (time.time()), never relative to program start.
- *_z fields are robust z-scores vs this patient's own baseline (median/MAD).
- quality is 0-1: share of frames/samples in the window that were valid.
- Any modality may be None (sensor missing / not ready). Consumers must cope.
"""
from typing import Optional, Literal, Dict, List
from pydantic import BaseModel, Field

SCHEMA_VERSION = "1.1"


class Face(BaseModel):
    score: float = Field(ge=0, le=100)            # personalised, 0 = neutral for this patient
    au4: float = 0.0                              # brow lowering z
    au67: float = 0.0                             # orbital tightening / cheek raise z
    au910: float = 0.0                            # nose wrinkle / upper lip raise z
    au43: float = 0.0                             # sustained eye closure z
    mouth: float = 0.0                            # jaw open / mouth stretch z (moan, cry shape)
    head_yaw: float = 0.0                         # degrees, for gating
    brow_lower: float = 0.0                       # raw 0-1 blendshape, kept for the debug overlay
    eye_squeeze: float = 0.0                      # raw 0-1 blendshape
    quality: float = Field(ge=0, le=1)            # valid-frame ratio in window
    contributors: Dict[str, float] = Field(default_factory=dict)          # top z-scores, e.g. {"au4": 3.1, "au67": 2.4}


class Pose(BaseModel):
    limb_speed_z: float
    jerk_z: float
    hand_face_z: float                            # negative = hand closer to face than usual (guarding)
    posture_shift_z: float
    quality: float = Field(ge=0, le=1)
    contributors: Dict[str, float] = Field(default_factory=dict)


class Audio(BaseModel):
    event: Literal["none", "moan", "whimper", "cry", "cough", "speech"]
    conf: float = Field(ge=0, le=1)
    level_db: Optional[float] = None


class Movement(BaseModel):                        # wrist IMU (MPU6050), later phase
    intensity_z: float
    jerk_z: float
    source: Literal["camera", "imu"] = "imu"


class Vitals(BaseModel):
    bpm: float
    bpm_delta: float                              # vs patient baseline
    spo2: Optional[float] = None                  # unreliable on MAX30102, label as such in UI
    quality: float = Field(ge=0, le=1)


class Fusion(BaseModel):
    state: Literal["calibrating", "calm", "watch", "alert"]
    score: float = Field(ge=0, le=100)
    reasons: List[str] = Field(default_factory=list)                # human-readable: "brow +3.1σ for 8 s"
    source: Literal["rules", "adaption", "mock"] = "rules"
    confidence: Optional[float] = None


class Observation(BaseModel):
    schema_version: str = SCHEMA_VERSION
    patient_id: str
    t_start: float                                # epoch s, window start
    t_end: float                                  # epoch s, window end
    emitted_at: float                             # epoch s, when this JSON was produced
    latency_ms: Optional[float] = None            # newest-frame capture -> emitted_at (slide 4 metric)
    calibrating: bool = False
    face: Optional[Face] = None
    pose: Optional[Pose] = None
    audio: Optional[Audio] = None
    movement: Optional[Movement] = None
    vitals: Optional[Vitals] = None
    fusion: Optional[Fusion] = None


if __name__ == "__main__":
    import json
    print(json.dumps(Observation.model_json_schema(), indent=2))
