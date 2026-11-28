"""Central configuration for DriveSense.

Every tunable number in the pipeline lives here so that the design documents
(docs/*.md) can point to a single source of truth.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
CACHE_DIR = ROOT / "cache"
RESULTS_DIR = ROOT / "results"
MODELS_DIR = ROOT / "models"
KB_PATH = ROOT / "knowledge_base" / "rules.json"

SEED = 42

# ---------------------------------------------------------------- Stage 1
SENSOR_HZ = 10            # harmonised IMU rate after resampling (dataset effective cadence ~10 Hz)
GPS_HZ = 1
WINDOW_S = 10             # fixed, non-overlapping 10 s windows
MIN_VALID_FRAC = 0.8      # window rejected (abstain) if <80 % of expected samples present

# Event detectors (sensor thresholds; harmonised axes: x = longitudinal, z-gyro = yaw)
HARD_BRAKE_MS2 = -3.0     # longitudinal decel below -3.0 m/s^2 ...
SUDDEN_ACCEL_MS2 = 2.5    # longitudinal accel above +2.5 m/s^2 ...
EVENT_MIN_DUR_S = 0.3     # ... sustained for >= 0.3 s
SWERVE_YAW_RADS = 0.35    # |yaw rate| above 0.35 rad/s ...
SWERVE_MIN_SPEED = 15.0   # ... while moving faster than 15 km/h
EVENT_MERGE_GAP_S = 1.0   # events closer than 1 s are merged into one

# Speed limits used for "over limit" features (LTV, Islamabad; see knowledge_base)
SPEED_LIMIT_KMH = {"secondary": 50, "highway": 80}

# Rule-based labels: V-SenseDrive paper Table 5 thresholds (arXiv:2509.18187)
RULES = dict(
    speeding_kmh=70,
    jerk_x=25, accel_x=2.5, pitch=0.12,
    lane_drift_gyro_y=0.6, lane_drift_speed=(5, 60),
    sharp_turn_gyro=1.0,
    inconsistent_jerk=12, inconsistent_ax_eps=0.3, inconsistent_speed=(10, 40),
)
# window-level aggregation of row-level rule labels
RULE_WINDOW_RISKY_FRAC = 0.10
RULE_WINDOW_AGGR_FRAC = 0.30

CLASSES = ["normal", "aggressive", "risky"]
RISK_LEVEL = {"normal": "low", "aggressive": "medium", "risky": "high"}

# ---------------------------------------------------------------- Stage 2
YOLO_WEIGHTS = MODELS_DIR / "yolov8n.pt"
YOLO_CONF = 0.35
YOLO_IOU = 0.5
YOLO_IMGSZ = 640
FRAME_SAMPLE_FPS = 1
COCO_TRAFFIC = {0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}

# ---------------------------------------------------------------- Stage 3
XGB_PARAMS = dict(
    n_estimators=300, max_depth=4, learning_rate=0.05,
    subsample=0.8, colsample_bytree=0.8, min_child_weight=3,
    reg_lambda=1.0, objective="multi:softprob", eval_metric="mlogloss",
    tree_method="hist", n_jobs=2,
)
VAE_PARAMS = dict(
    hidden=(64, 32), latent=8, lr=1e-3, weight_decay=1e-5,
    batch_size=64, max_epochs=200, patience=20, kl_warmup_epochs=20,
    beta=1.0, val_frac=0.15,
)
FUSION_W_GRID = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]
FUSION_T_GRID = [round(x, 2) for x in [i / 40 for i in range(4, 37)]]   # 0.10 .. 0.90

# ---------------------------------------------------------------- Guardrails / abstention
ABSTAIN_MIN_CONF = 0.45   # abstain (refer to human) if classifier confidence below this (79 % coverage, session model)
OOD_Z_MAX = 6.0           # any feature beyond 6 sigma of training data -> treat as sensor fault / OOD
NUM_TOL_ABS = 0.6
NUM_TOL_REL = 0.03

# ---------------------------------------------------------------- Stage 4
RAG_TOP_K = 3
LLM_TEMPERATURE = 0.2
LLM_MAX_TOKENS = 600
LLM_TIMEOUT_S = 30
LLM_MAX_REPAIRS = 1
GEMINI_MODEL = "gemini-2.5-flash"
GROQ_MODEL = "llama-3.3-70b-versatile"
