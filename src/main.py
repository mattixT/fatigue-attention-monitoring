# =============================================================================
# main.py — Modules A, B & C: Acquisition, Extraction and Alarm Pipeline
# =============================================================================
# Application entry point.
# Responsibilities:
#   1. Open the webcam via OpenCV (Module A).
#   2. Pre-process and resize video frames (Module A).
#   3. Run FaceMeshDetector to extract landmarks (Module B).
#   4. Compute EAR and MAR in real time (Module B).
#   5. Apply consecutive-frame logic to reduce false positives (Module C).
#   6. Trigger non-blocking async audio alarms (Module C).
#   7. Render an on-screen UI with metrics and alerts (Module C).
#
# Command-line usage:
#   python main.py               → full session (manual label switching)
#   python main.py --label 0     → mini-session "normal"
#   python main.py --label 1     → mini-session "drowsy"
#   python main.py --label 2     → mini-session "distracted"
#   python main.py --label 3     → mini-session "yawn"
#   python main.py --label drowsy → same as --label 1
#
# Compatible with macOS and Windows.
# =============================================================================

import sys
import argparse
import cv2
import time
import numpy as np
import pickle
import pandas as pd
from collections import deque
from pathlib import Path

# Centralised project configuration
import config

# Cross-platform utilities (e.g. async audio alarm)
from utils import play_alarm_sound

# MediaPipe-based face detector
from detector import FaceMeshDetector

# Module D logger is used in auto_collector.py, not here.
# from logger import SessionLogger, LABEL_MAP, LABEL_NAME_TO_ID


def initialize_camera(camera_index: int, width: int, height: int, fps: int) -> cv2.VideoCapture:
    """
    Opens and configures the webcam via OpenCV.

    Sets the desired resolution and frame rate, then verifies the device
    opened successfully before returning the capture object.

    Args:
        camera_index (int): Webcam index (0 = first available).
        width (int): Desired frame width in pixels.
        height (int): Desired frame height in pixels.
        fps (int): Target frames per second.

    Returns:
        cv2.VideoCapture: Opened and configured VideoCapture object.

    Raises:
        SystemExit: Exits if the webcam cannot be opened.
    """
    cap = cv2.VideoCapture(camera_index)

    # Exit early if the device could not be opened.
    if not cap.isOpened():
        print(
            f"[ERROR] Cannot open webcam at index {camera_index}.\n"
            "Check that the camera is connected and not in use by another application."
        )
        sys.exit(1)

    # Request the desired resolution and FPS from the hardware.
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, fps)

    # Read back the values actually applied by the hardware.
    actual_width = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    actual_height = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    actual_fps = cap.get(cv2.CAP_PROP_FPS)

    print(
        f"[INFO] Webcam ready.\n"
        f"       Resolution: {int(actual_width)}x{int(actual_height)} px\n"
        f"       FPS:        {actual_fps:.1f}"
    )

    return cap


def preprocess_frame(frame: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Pre-processes a single BGR frame from OpenCV.

    Performs two operations:
      1. Resize to the target resolution defined in config.py.
      2. Convert colour space from BGR (OpenCV) to RGB (MediaPipe).

    Returns both versions: BGR for OpenCV drawing and RGB for MediaPipe inference.

    Args:
        frame (np.ndarray): Raw BGR frame from VideoCapture, shape (H, W, 3).

    Returns:
        tuple[np.ndarray, np.ndarray]: (frame_bgr, frame_rgb).
    """
    # Resize to the configured resolution using AREA interpolation.
    frame_bgr = cv2.resize(
        frame,
        (config.FRAME_WIDTH, config.FRAME_HEIGHT),
        interpolation=cv2.INTER_AREA
    )

    # Convert from BGR (OpenCV default) to RGB (required by MediaPipe).
    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

    return frame_bgr, frame_rgb


def release_resources(cap: cv2.VideoCapture, detector: FaceMeshDetector) -> None:
    """
    Releases the webcam, MediaPipe resources, and closes all OpenCV windows.

    Args:
        cap (cv2.VideoCapture): VideoCapture object to release.
        detector (FaceMeshDetector): MediaPipe detector instance to close.
    """
    cap.release()
    detector.close()
    cv2.destroyAllWindows()
    print("[INFO] Resources released. Program exited successfully.")


def parse_args() -> argparse.Namespace:
    """
    Parses command-line arguments for runtime configuration.
    """
    parser = argparse.ArgumentParser(
        description="Driver Fatigue & Attention Monitoring System — Live Demo.",
        formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument(
        "--mode",
        type=str,
        default="cv",
        choices=["cv", "ml"],
        help="Detection mode: 'cv' (geometric thresholds) or 'ml' (Random Forest on temporal windows)."
    )
    return parser.parse_args()


def main() -> None:
    """
    Main monitoring loop.

    Coordinates the unified pipeline of Modules A, B and C:
      1. Parse command-line arguments (--mode cv or ml).
      2. Initialise the webcam (Module A) and FaceMeshDetector (Module B).
      3. Read and pre-process each frame (Module A).
      4. Detect facial landmarks and compute EAR and MAR (Module B).
      5. Apply CV or ML logic and trigger async alarms (Module C).
      6. Render the on-screen UI with high-contrast text.
      7. Handle clean exit on 'q' key press.
    """
    # Parse command-line arguments.
    args = parse_args()

    print(f"[INFO] Starting Driver Fatigue & Attention Monitoring System — mode: {args.mode.upper()}")

    # --- LOAD ML MODEL (if requested) ---
    rf_model = None
    if args.mode == "ml":
        model_path = Path(__file__).parent.parent / "models" / "rf_model.pkl"
        if not model_path.exists():
            print(f"[ERROR] ML model not found at {model_path}. Run src/train_model.py first.")
            sys.exit(1)
        with open(model_path, "rb") as f:
            rf_model = pickle.load(f)
        print("[INFO] Random Forest model loaded for real-time inference.")

    # --- INITIALISE COMPONENTS (Modules A and B) ---
    cap = initialize_camera(
        camera_index=config.CAMERA_INDEX,
        width=config.FRAME_WIDTH,
        height=config.FRAME_HEIGHT,
        fps=config.FRAME_RATE_TARGET
    )

    # Instantiate the MediaPipe face detector.
    detector = FaceMeshDetector(
        static_image_mode=False,
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    )

    # --- INITIALISE COUNTERS AND STATES (Module C) ---

    # Consecutive-frame counters — core of the false-positive reduction logic.
    ear_consec_counter = 0
    mar_consec_counter = 0
    distraction_consec_counter = 0

    # Temporal buffer for ML mode.
    window_size = 15
    temporal_buffer = deque(maxlen=window_size)
    ml_confidence_str = ""

    # Active alarm states for fatigue, yawn and distraction.
    fatigue_alarm_active = False
    yawn_alarm_active = False
    distraction_alarm_active = False

    # Variables for computing and displaying real FPS.
    prev_time = 0
    fps_display = 0.0

    print("[INFO] System ready. Point the webcam at your face.")
    print("[INFO] Press 'q' on the video window to quit.")

    try:
        while True:
            # Read one frame from the webcam.
            ret, frame = cap.read()
            if not ret:
                print("[ERROR] Cannot read frame from webcam. Stopping loop.")
                break

            # --- PRE-PROCESSING (Module A) ---
            # frame_bgr → used for OpenCV drawing and GUI rendering
            # frame_rgb → passed to MediaPipe for face tracking
            frame_bgr, frame_rgb = preprocess_frame(frame)

            # --- FEATURE EXTRACTION (Module B) ---
            # Returns a list of 3D landmarks scaled to pixel coordinates.
            landmarks = detector.get_landmarks(
                frame_rgb=frame_rgb,
                width=config.FRAME_WIDTH,
                height=config.FRAME_HEIGHT
            )

            # --- ANALYSIS AND ALARM LOGIC (Module C) ---
            face_detected = landmarks is not None

            if face_detected:
                # 1. EAR for both eyes and their average.
                ear_left, ear_right, ear_mean = detector.calculate_ear(landmarks)

                # 2. MAR for mouth openness.
                mar_val = detector.calculate_mar(landmarks)

                # 3. Head pose and gaze direction.
                roll, pitch, yaw = detector.compute_head_pose(landmarks, config.FRAME_WIDTH, config.FRAME_HEIGHT)
                gaze_vert_avg, gaze_horiz_avg = detector.compute_gaze(landmarks)

                # Distraction flag used by both UI and CV mode.
                is_head_distracted = (
                    abs(yaw) > config.YAW_THRESHOLD or
                    abs(roll) > config.ROLL_THRESHOLD or
                    pitch < config.PITCH_THRESHOLD
                )

                # Gaze compensation: driver is turned but eyes correct back to road.
                is_compensating = False
                if yaw > config.YAW_THRESHOLD and gaze_horiz_avg < 0.25:
                    is_compensating = True
                elif yaw < -config.YAW_THRESHOLD and gaze_horiz_avg > 0.75:
                    is_compensating = True
                elif pitch < config.PITCH_THRESHOLD and gaze_vert_avg < 0.35:
                    is_compensating = True

                is_distracted = (is_head_distracted and not is_compensating) or (gaze_vert_avg > config.GAZE_DOWN_THRESHOLD)

                # --- UPDATE COUNTERS (visual for all modes, logical for CV) ---
                if ear_mean < config.EAR_THRESHOLD:
                    ear_consec_counter += 1
                else:
                    ear_consec_counter = 0

                if mar_val > config.MAR_THRESHOLD:
                    mar_consec_counter += 1
                else:
                    mar_consec_counter = 0

                if is_distracted:
                    distraction_consec_counter += 1
                else:
                    distraction_consec_counter = max(0, distraction_consec_counter - 2)


                # --- ALARM LOGIC ---
                if args.mode == "cv":
                    # =========================================================================
                    # GEOMETRIC APPROACH WITH TEMPORAL WINDOW (fixed thresholds)
                    # =========================================================================
                    
                    if ear_consec_counter >= config.EAR_CONSEC_FRAMES:
                        fatigue_alarm_active = True
                        play_alarm_sound(frequency=2200, duration_ms=300)
                    else:
                        fatigue_alarm_active = False

                    if mar_consec_counter >= config.MAR_CONSEC_FRAMES:
                        yawn_alarm_active = True
                        play_alarm_sound(frequency=1600, duration_ms=300)
                    else:
                        yawn_alarm_active = False

                    if distraction_consec_counter >= config.DISTRACTION_CONSEC_FRAMES:
                        distraction_alarm_active = True
                        play_alarm_sound(frequency=1000, duration_ms=400)
                    elif distraction_consec_counter == 0:
                        distraction_alarm_active = False

                else:
                    # =========================================================================
                    # MACHINE LEARNING APPROACH (Random Forest on temporal buffer)
                    # =========================================================================
                    current_features = {
                        'ear_mean': ear_mean,
                        'mar': mar_val,
                        'pitch': pitch,
                        'yaw': yaw,
                        'roll': roll,
                        'gaze_vert': gaze_vert_avg,
                        'gaze_horiz': gaze_horiz_avg
                    }
                    temporal_buffer.append(current_features)
                    
                    # Reset alarms at the start of each frame in ML mode.
                    fatigue_alarm_active = False
                    yawn_alarm_active = False
                    distraction_alarm_active = False
                    
                    if len(temporal_buffer) == window_size:
                        df_temp = pd.DataFrame(list(temporal_buffer))
                        df_mean = df_temp.mean().add_suffix('_mean')
                        df_std = df_temp.std(ddof=1).add_suffix('_std')
                        X = pd.concat([df_mean, df_std]).to_frame().T
                        
                        pred_label = rf_model.predict(X)[0]
                        pred_proba = rf_model.predict_proba(X)[0]

                        
                        if pred_label == 1:
                            fatigue_alarm_active = True
                            play_alarm_sound(frequency=2200, duration_ms=300)
                        elif pred_label == 2:
                            distraction_alarm_active = True
                            play_alarm_sound(frequency=1000, duration_ms=400)
                        elif pred_label == 3:
                            yawn_alarm_active = True
                            play_alarm_sound(frequency=1600, duration_ms=300)

                # --- DRAW LANDMARKS FOR VISUAL FEEDBACK ---
                # Coloured dots on key points confirm that Face Mesh is tracking correctly.
                # Eyes (green = normal, red = fatigue alarm):
                eye_color = (0, 0, 255) if fatigue_alarm_active else (0, 255, 0)
                for idx in FaceMeshDetector.LEFT_EYE_INDICES:
                    pt = landmarks[idx]
                    cv2.circle(frame_bgr, (int(pt[0]), int(pt[1])), 2, eye_color, -1)
                for idx in FaceMeshDetector.RIGHT_EYE_INDICES:
                    pt = landmarks[idx]
                    cv2.circle(frame_bgr, (int(pt[0]), int(pt[1])), 2, eye_color, -1)

                # Mouth (green = normal, orange = yawn alarm):
                mouth_color = (0, 140, 255) if yawn_alarm_active else (0, 255, 0)
                # Outer horizontal points
                for idx in FaceMeshDetector.MOUTH_HORIZ:
                    pt = landmarks[idx]
                    cv2.circle(frame_bgr, (int(pt[0]), int(pt[1])), 2, mouth_color, -1)
                # Inner vertical points
                for p_top, p_bot in FaceMeshDetector.MOUTH_VERT_INDICES:
                    pt_t = landmarks[p_top]
                    pt_b = landmarks[p_bot]
                    cv2.circle(frame_bgr, (int(pt_t[0]), int(pt_t[1])), 2, mouth_color, -1)
                    cv2.circle(frame_bgr, (int(pt_b[0]), int(pt_b[1])), 2, mouth_color, -1)
            else:
                # No face detected — reset all consecutive counters and alarms.
                ear_consec_counter = 0
                mar_consec_counter = 0
                distraction_consec_counter = 0
                if args.mode == "ml":
                    temporal_buffer.clear()
                    ml_confidence_str = ""
                    
                fatigue_alarm_active = False
                yawn_alarm_active = False
                distraction_alarm_active = False

            # --- UI RENDERING ---

            # Status line (top left)
            mode_prefix = "[ML] " if args.mode == "ml" else "[CV] "
            if not face_detected:
                cv2.putText(frame_bgr, mode_prefix + "STATUS: NO FACE DETECTED", (15, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2, cv2.LINE_AA)
            elif fatigue_alarm_active:
                cv2.putText(frame_bgr, mode_prefix + "STATUS: FATIGUE ALERT / MICROSLEEP!", (15, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2, cv2.LINE_AA)
            elif distraction_alarm_active:
                cv2.putText(frame_bgr, mode_prefix + "STATUS: DISTRACTION (GAZE/HEAD)!", (15, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2, cv2.LINE_AA)
            elif yawn_alarm_active:
                cv2.putText(frame_bgr, mode_prefix + "STATUS: YAWN ALERT!", (15, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 140, 255), 2, cv2.LINE_AA)
            else:
                cv2.putText(frame_bgr, mode_prefix + "STATUS: DRIVER ATTENTIVE", (15, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2, cv2.LINE_AA)

            # ML confidence string (shown only in ml mode when a face is present)
            if args.mode == "ml" and face_detected:
                cv2.putText(frame_bgr, ml_confidence_str, (15, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 100, 255), 2, cv2.LINE_AA)

            # Metrics panel (left side)
            if face_detected:
                # Push panel down to make room for the confidence string in ML mode.
                y_offset = 30 if args.mode == "ml" else 0
                
                # EAR
                ear_color = (0, 0, 255) if ear_mean < config.EAR_THRESHOLD else (0, 255, 0)
                cv2.putText(frame_bgr, f"EAR (Eye Openness): {ear_mean:.3f} / Threshold: {config.EAR_THRESHOLD}", (15, 75 + y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.55, ear_color, 2, cv2.LINE_AA)

                # MAR
                mar_color = (0, 140, 255) if mar_val > config.MAR_THRESHOLD else (0, 255, 0)
                cv2.putText(frame_bgr, f"MAR (Mouth Openness): {mar_val:.3f} / Threshold: {config.MAR_THRESHOLD}", (15, 105 + y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.55, mar_color, 2, cv2.LINE_AA)

                # Head pose and gaze
                pose_color = (0, 0, 255) if is_head_distracted else (255, 255, 0)
                gaze_color = (0, 0, 255) if gaze_vert_avg > config.GAZE_DOWN_THRESHOLD else (255, 255, 0)
                cv2.putText(frame_bgr, f"Pitch: {pitch:.1f} | Yaw: {yaw:.1f}", (15, 135 + y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.5, pose_color, 1, cv2.LINE_AA)
                cv2.putText(frame_bgr, f"Gaze Vert: {gaze_vert_avg:.3f} | Horiz: {gaze_horiz_avg:.3f}", (15, 160 + y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.5, gaze_color, 1, cv2.LINE_AA)

                if is_compensating:
                    cv2.putText(frame_bgr, "[GAZE COMPENSATED]", (15, 185 + y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1, cv2.LINE_AA)

                # Consecutive frame counters
                cv2.putText(frame_bgr, f"Eyes Closed Frames: {ear_consec_counter} / {config.EAR_CONSEC_FRAMES}", (15, 210 + y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
                cv2.putText(frame_bgr, f"Yawning Frames: {mar_consec_counter} / {config.MAR_CONSEC_FRAMES}", (15, 235 + y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
                cv2.putText(frame_bgr, f"Distracted Frames: {distraction_consec_counter} / {config.DISTRACTION_CONSEC_FRAMES}", (15, 260 + y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

            # --- REAL FPS DISPLAY ---
            curr_time = time.time()
            fps_display = 1.0 / (curr_time - prev_time + 1e-6)
            prev_time = curr_time

            # Show actual FPS in the bottom-left corner.
            cv2.putText(
                frame_bgr,
                f"FPS: {fps_display:.1f}",
                (15, config.FRAME_HEIGHT - 15),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4, (150, 150, 150), 1, cv2.LINE_AA
            )

            # Display the frame.
            cv2.imshow("Driver Fatigue & Attention Monitoring - AI LAB", frame_bgr)

            # --- KEYBOARD HANDLING ---
            # waitKey(1) returns the ASCII code of the pressed key.
            # Mask with 0xFF for 64-bit system compatibility.
            key = cv2.waitKey(1) & 0xFF

            # 'q' — clean exit
            if key == ord('q'):
                print("[INFO] 'q' pressed. Closing pipeline...")
                break

    except KeyboardInterrupt:
        print("[INFO] Keyboard interrupt detected (Ctrl+C).")

    finally:
        release_resources(cap, detector)


if __name__ == "__main__":
    main()
