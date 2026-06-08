"""
logger.py — Module D: Data Logging and Collection for ML Training
Implements the data recording system for the experimental study on
reducing false positives
1. Create a uniquely named CSV file for each recording session.
2. Write one data row per processed frame (all metrics).
3. Support real-time manual labelling via keyboard input.
4. Print a summary of statistics at the end of each session.
Session modes:
- FULL session: started without label_override. The user switches labels
    manually by pressing 0/1/2/3 during recording.
    File name: session_YYYYMMDD_HHMMSS.csv
- MONO-LABEL mini-session: started with label_override. The label is
    fixed for the entire session and cannot be changed via keyboard.
    Ideal for quickly collecting samples of a single behaviour.
    File name: session_YYYYMMDD_HHMMSS_<label_name>.csv
 """

import csv
import time
from pathlib import Path
from datetime import datetime
from typing import Optional

import config

# Maps numeric label IDs to their text names.
# Keys 0-3 let the user switch scenario without stopping the video loop.
LABEL_MAP: dict[int, str] = {
    0: "normal",       # Attentive driving: eyes open, gaze straight ahead
    1: "drowsy",       # Fatigue/sleepiness: eyes closing, head drooping
    2: "distracted",   # Distraction: gaze to the side or downward (phone)
    3: "yawn",         # Yawning: mouth visibly wide open
}

# Reverse map: text name → numeric ID.
LABEL_NAME_TO_ID: dict[str, int] = {v: k for k, v in LABEL_MAP.items()}

# CSV column names in write order.
CSV_COLUMNS: list[str] = [
    # --- Session metadata ---
    "timestamp_ms",        # Time elapsed since session start (ms)

    # --- Module B: raw geometric metrics ---
    "ear_left",            # Eye Aspect Ratio – left eye
    "ear_right",           # Eye Aspect Ratio – right eye
    "ear_mean",            # Mean EAR (primary drowsiness metric)
    "mar",                 # Mouth Aspect Ratio (yawn detection)

    # --- Module B: Head Pose (Euler angles in degrees) ---
    "roll",                # Lateral head tilt
    "pitch",               # Vertical head tilt (negative = head down)
    "yaw",                 # Horizontal head rotation (lateral distraction)

    # --- Module B: Gaze Direction (ratio 0.0–1.0) ---
    "gaze_vert",           # Vertical gaze (>0.68 = looking down)
    "gaze_horiz",          # Horizontal gaze (0.5 = centre, <0.3 or >0.7 = sideways)

    # --- Module C: consecutive counters (key temporal features) ---
    "ear_consec",          # Consecutive frames with EAR below threshold
    "mar_consec",          # Consecutive frames with MAR above threshold
    "distraction_consec",  # Consecutive frames with distracted head/gaze

    # --- Module C: active alarm states (0 or 1) ---
    "fatigue_alarm",       # 1 if fatigue alarm is active, 0 otherwise
    "yawn_alarm",          # 1 if yawn alarm is active, 0 otherwise
    "distraction_alarm",   # 1 if distraction alarm is active, 0 otherwise

    # --- Ground Truth (Manual Label) ---
    "label",               # Numeric label (0=normal, 1=drowsy, 2=distracted, 3=yawn)
    "label_name",          # Text label (for CSV readability)
    "face_detected",       # 1 if a face was detected in this frame, 0 otherwise
]

# Alarm activation count columns
CSV_COLUMNS += [
    "fatigue_alarm_count",
    "yawn_alarm_count",
    "distraction_alarm_count",
]

class SessionLogger:
    """
    Data recording session manager for Module D.
    """

    def __init__(self, label_override: Optional[int] = None) -> None:
        """
        Initializes the logging session and creates the CSV file.
        Generates a unique file name from the current timestamp. If
        label_override is given, the session runs in mono-label mode:
        the file name includes the label name as a suffix and keyboard
        label switching is disabled for the entire session.
        File name formats:
          - Full session:      session_YYYYMMDD_HHMMSS.csv
          - Mini-session:      session_YYYYMMDD_HHMMSS_<label_name>.csv
            (e.g. session_20260604_143000_drowsy.csv)
        """
        # Build the absolute path to data/ using pathlib.
        project_root = Path(__file__).parent.parent
        data_dir = project_root / config.DATA_OUTPUT_DIR

        # Create data/ if it does not exist (exist_ok=True avoids errors if already present).
        data_dir.mkdir(parents=True, exist_ok=True)

        # Session start timestamp used in the file name.
        session_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        # Choose session mode based on label_override.
        if label_override is not None:
            # --- MONO-LABEL MINI-SESSION MODE ---
            if label_override not in LABEL_MAP:
                raise ValueError(
                    f"label_override={label_override!r} is not valid. "
                    f"Accepted values: {list(LABEL_MAP.keys())} "
                    f"or names: {list(LABEL_MAP.values())}"
                )
            # Store the fixed label and set the lock flag.
            self._current_label: int = label_override
            # _label_locked prevents changes via set_label().
            self._label_locked: bool = True
            # Include the label name in the file name for easy identification.
            label_suffix = LABEL_MAP[label_override]
            filename = f"session_{session_timestamp}_{label_suffix}.csv"
        else:
            # --- FULL SESSION MODE ---
            # Label starts at 0 ("normal") and can be changed via keyboard.
            self._current_label = 0
            self._label_locked = False
            filename = f"session_{session_timestamp}.csv"

        # Full path of this session's CSV file.
        self._csv_path: Path = data_dir / filename

        # Absolute session start time (ms), used to compute per-frame relative timestamps.
        self._session_start_ms: float = time.perf_counter() * 1000.0

        # Internal counters for end-of-session statistics.
        self._total_frames: int = 0
        self._frames_per_label: dict[int, int] = {k: 0 for k in LABEL_MAP}
        # Alarm activation counts (incremented on each False→True transition).
        self._fatigue_alarm_count: int = 0
        self._yawn_alarm_count: int = 0
        self._distraction_alarm_count: int = 0

        # Previous alarm states for transition detection.
        self._prev_fatigue_alarm: bool = False
        self._prev_yawn_alarm: bool = False
        self._prev_distraction_alarm: bool = False
        self._csv_file = open(self._csv_path, mode="w", newline="", encoding="utf-8")

        # Create the CSV writer with comma delimiter (standard).
        self._writer = csv.DictWriter(self._csv_file, fieldnames=CSV_COLUMNS)

        # Write the header row as the first line of the CSV.
        self._writer.writeheader()

        # Print a startup banner that reflects the current mode.
        print(f"\n[MODULE D] Logging session started.")
        print(f"           File: {self._csv_path}")
        if self._label_locked:
            # Mini-session: clearly state that the label is fixed.
            print(f"           Mode: MONO-LABEL MINI-SESSION")
            print(f"           Fixed label: {self._current_label} ({LABEL_MAP[self._current_label].upper()})")
            print(f"           (Keyboard label switching is disabled)")
        else:
            # Full session: remind the user of available keys.
            print(f"           Mode: FULL SESSION")
            print(f"           Keys: 0=Normal | 1=Drowsy | 2=Distracted | 3=Yawn")

    def set_label(self, label: int) -> None:
        """
        Sets the current manual label for subsequent frames.
        In FULL SESSION mode: changes the active label; applies to all
        following frames until the next call.
        In MINI-SESSION mode (label_locked=True): the operation is ignored
        and a warning is printed. This prevents accidentally contaminating
        a mono-label session by pressing 0-3 during recording.
        Args:
            label (int): Label value to set.
                         Must be a valid key in LABEL_MAP (0, 1, 2 or 3).
        """
        # In mono-label mode, label changes are disabled.
        if self._label_locked:
            print(
                f"[MODULE D] ⚠ Label change ignored: mono-label session locked to "
                f"{self._current_label} ({LABEL_MAP[self._current_label].upper()}). "
                f"Press 'q' to stop."
            )
            return

        # Validate the label before applying it.
        if label not in LABEL_MAP:
            print(f"[MODULE D] Label {label} is not valid. Accepted values: {list(LABEL_MAP.keys())}")
            return

        self._current_label = label
        print(f"[MODULE D] Label set → {label} ({LABEL_MAP[label].upper()})")

    def get_label(self) -> int:
        """
        Returns the currently active manual label.
        """
        return self._current_label

    def get_label_name(self) -> str:
        """
        Returns the text name of the currently active label.
        """
        return LABEL_MAP[self._current_label]

    @property
    def is_label_locked(self) -> bool:
        """
        Indicates whether the session is in mono-label mode with a locked label.
        """
        return self._label_locked

    def log_frame(
        self,
        face_detected: bool,
        ear_left: float = 0.0,
        ear_right: float = 0.0,
        ear_mean: float = 0.0,
        mar: float = 0.0,
        roll: float = 0.0,
        pitch: float = 0.0,
        yaw: float = 0.0,
        gaze_vert: float = 0.5,
        gaze_horiz: float = 0.5,
        ear_consec: int = 0,
        mar_consec: int = 0,
        distraction_consec: int = 0,
        fatigue_alarm: bool = False,
        yawn_alarm: bool = False,
        distraction_alarm: bool = False,
    ) -> None:

        # Time elapsed since session start, in milliseconds.
        timestamp_ms = (time.perf_counter() * 1000.0) - self._session_start_ms

        # If the face was not detected, write empty strings for numeric
        # features so that pandas will interpret them as NaN instead of 0.0.
        if not face_detected:
            ear_left_val = ""
            ear_right_val = ""
            ear_mean_val = ""
            mar_val = ""
            roll_val = ""
            pitch_val = ""
            yaw_val = ""
            gaze_vert_val = ""
            gaze_horiz_val = ""
        else:
            ear_left_val = round(ear_left, 5)
            ear_right_val = round(ear_right, 5)
            ear_mean_val = round(ear_mean, 5)
            mar_val = round(mar, 5)
            roll_val = round(roll, 3)
            pitch_val = round(pitch, 3)
            yaw_val = round(yaw, 3)
            gaze_vert_val = round(gaze_vert, 4)
            gaze_horiz_val = round(gaze_horiz, 4)

        # Build the row dictionary (keys = CSV column names).
        row = {
            "timestamp_ms":       round(timestamp_ms, 2),
            "ear_left":           ear_left_val,
            "ear_right":          ear_right_val,
            "ear_mean":           ear_mean_val,
            "mar":                mar_val,
            "roll":               roll_val,
            "pitch":              pitch_val,
            "yaw":                yaw_val,
            "gaze_vert":          gaze_vert_val,
            "gaze_horiz":         gaze_horiz_val,
            "ear_consec":         ear_consec,
            "mar_consec":         mar_consec,
            "distraction_consec": distraction_consec,
            # Convert booleans to integers (1/0) for pandas and sklearn compatibility.
            "fatigue_alarm":      int(fatigue_alarm),
            "yawn_alarm":         int(yawn_alarm),
            "distraction_alarm":  int(distraction_alarm),
            "label":              self._current_label,
            "label_name":         LABEL_MAP[self._current_label],
            "face_detected":      int(face_detected),
            "fatigue_alarm_count": self._fatigue_alarm_count,
            "yawn_alarm_count": self._yawn_alarm_count,
            "distraction_alarm_count": self._distraction_alarm_count,
        }

        # Write the row to the CSV via DictWriter.
        self._writer.writerow(row)

        # Update internal counters for end-of-session statistics.
        self._total_frames += 1
        self._frames_per_label[self._current_label] += 1

        # Detect False→True transitions and increment activation counts.
        if fatigue_alarm and not self._prev_fatigue_alarm:
            self._fatigue_alarm_count += 1
        if yawn_alarm and not self._prev_yawn_alarm:
            self._yawn_alarm_count += 1
        if distraction_alarm and not self._prev_distraction_alarm:
            self._distraction_alarm_count += 1

        # Save current alarm states for the next frame's transition check.
        self._prev_fatigue_alarm = bool(fatigue_alarm)
        self._prev_yawn_alarm = bool(yawn_alarm)
        self._prev_distraction_alarm = bool(distraction_alarm)

    def flush(self) -> None:
        """
        Forces the internal write buffer to disk.
        """
        # Flush the CSV file's internal buffer to disk.
        self._csv_file.flush()

    def close(self) -> None:
        """
        Closes the CSV file and prints end-of-session summary statistics.
        """
        # Flush and close the file.
        self._csv_file.flush()
        self._csv_file.close()

        # Compute total session duration in seconds.
        duration_s = (time.perf_counter() * 1000.0 - self._session_start_ms) / 1000.0

        # Print final statistics for the academic report.
        print("\n" + "=" * 60)
        print("[MODULE D] LOGGING SESSION ENDED")
        print("=" * 60)
        print(f"  Saved file:       {self._csv_path}")
        print(f"  Mode:             {'MONO-LABEL (' + LABEL_MAP[self._current_label].upper() + ')' if self._label_locked else 'FULL (multi-label)'}")
        print(f"  Session duration: {duration_s:.1f} seconds")
        print(f"  Total frames:     {self._total_frames}")
        print(f"  Average FPS:      {self._total_frames / max(duration_s, 0.001):.1f}")
        print()
        print("  Sample distribution by label:")
        for label_id, label_name in LABEL_MAP.items():
            count = self._frames_per_label[label_id]
            pct = (count / max(self._total_frames, 1)) * 100
            bar = "█" * int(pct / 2)
            print(f"    [{label_id}] {label_name:<12} → {count:>6} frames ({pct:5.1f}%)  {bar}")
        print("=" * 60)

    @property
    def session_path(self) -> Path:
        """
        Returns the absolute path of the current session's CSV file.
        """
        return self._csv_path

    @property
    def total_frames(self) -> int:
        """
        Returns the total number of frames logged in the current session.
        """
        return self._total_frames
