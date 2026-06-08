# =============================================================================
# config.py — Centralised Project Configuration
# =============================================================================
# All tunable constants and parameters live here.
# Keeping configuration in one place means thresholds can be adjusted
# without touching any other module's logic.
# Start here to understand how the system behaves.
# =============================================================================

# --- MODULE A: Video Acquisition Parameters ---

# Webcam index. 0 = first available camera.
# On machines with multiple cameras you may need 1 or 2.
CAMERA_INDEX: int = 0

# Frame width in pixels. 640 px gives enough detail for MediaPipe Face Mesh
# while keeping processing smooth (>25 FPS) on non-dedicated hardware.
FRAME_WIDTH: int = 640

# Frame height in pixels. 640×480 is VGA (4:3), supported by nearly all
# built-in webcams.
FRAME_HEIGHT: int = 480

# Target FPS requested from the webcam. OpenCV will try to honour this value,
# but the actual FPS depends on hardware. Also used as a reference when
# calibrating the temporal windows in Module C.
FRAME_RATE_TARGET: int = 30


# --- MODULE B: Geometric Detection Thresholds ---

# .task model file — download instructions in README.md
from pathlib import Path
MODEL_PATH: Path = Path(__file__).parent.parent / "models" / "face_landmarker.task"

# Eye Aspect Ratio (EAR) threshold. Below this value the eye is considered
# "closed". 0.25 is the reference from the literature (Soukupová & Čech, 2016);
# fine-tune it experimentally using Module D data.
EAR_THRESHOLD: float = 0.25

# Mouth Aspect Ratio (MAR) threshold. Above this value the mouth is considered
# "open" (possible yawn). Empirically determined.
MAR_THRESHOLD: float = 0.65

# --- MODULE B: Head Pose Estimation Thresholds ---
# Head orientation is described by three Euler angles (degrees) computed via
# cv2.solvePnP using 6 facial landmarks and a canonical 3D model.

# ROLL threshold: lateral head tilt (Z-axis).
# Set to 30.0° to tolerate asymmetric driving postures.
ROLL_THRESHOLD: float = 30.0

# PITCH threshold: vertical head tilt (X-axis). Negative = head down.
# Raised to -20.0° (was -12.0°) to allow brief glances at the dashboard.
PITCH_THRESHOLD: float = -20.0

# YAW threshold: horizontal head rotation (Y-axis). Absolute value = lateral distraction.
# Raised to 35.0° (was 25.0°) to allow wider mirror checks.
YAW_THRESHOLD: float = 35.0

# --- MODULE B: Gaze Direction Thresholds ---
# The vertical gaze ratio measures the iris position relative to the upper and
# lower eyelid edges: 0.0 = looking up, 0.5 = straight ahead (neutral),
# 1.0 = looking down.

# Vertical threshold: gaze_vert_avg above this → looking down.
# Correlates with reading a phone on the lap or looking at the dashboard.
GAZE_DOWN_THRESHOLD: float = 0.68


# --- MODULE C: Temporal Window Parameters ---

# Consecutive frames kept in the temporal buffer (deque).
# At 30 FPS, 15 frames cover ~0.5 s.
# A natural blink lasts ~150–400 ms (≤ 12 frames at 30 FPS):
# if EAR stays low for MORE than EAR_CONSEC_FRAMES frames, it is a microsleep.
EAR_CONSEC_FRAMES: int = 15

# Consecutive frames with a high MAR needed to confirm a yawn.
# A yawn typically lasts 2–6 s; this is a conservative threshold.
MAR_CONSEC_FRAMES: int = 20

# Consecutive frames where head and/or gaze indicate distraction.
# Set high (45 frames = 1.5 s at 30 FPS) to tolerate brief mirror or
# dashboard glances without triggering false positives.
DISTRACTION_CONSEC_FRAMES: int = 45


# --- MODULE D: Logging and Output ---

# Subfolder where CSV files recorded during test sessions are saved.
# The absolute path is built dynamically in logger.py using pathlib.Path.
DATA_OUTPUT_DIR: str = "data"

# Default CSV output file name for the current session.
CSV_FILENAME: str = "session_log.csv"
