"""auto_collector.py — Automatic Data Collection Teleprompter
This script collects automatically labeled data for training.
It shows instructions on screen and logs the corresponding labels in the CSV file.
"""
import sys
import cv2
import time
import numpy as np
import argparse
import random

import config
from utils import play_alarm_sound
from detector import FaceMeshDetector
from logger import SessionLogger

# TELEPROMPTER TIMELINE (Duration, Label_ID, Text on screen)
# Labels: 0=Normal, 1=Drowsy, 2=Distracted, 3=Yawn

TIMELINE = [
    (5.0,  0, "GET READY..."),
    (10.0, 0, "NORMAL DRIVING"),
    
    (4.0,  3, "YAWN NOW!"),
    (5.0,  0, "NORMAL DRIVING"),
    (4.0,  3, "YAWN NOW!"),
    (5.0,  0, "NORMAL DRIVING"),

    (3.0,  1, "SLEEP ATTACK (CLOSE EYES)!"),
    (5.0,  0, "NORMAL DRIVING"),
    (3.0,  1, "SLEEP ATTACK (CLOSE EYES)!"),
    (5.0,  0, "NORMAL DRIVING"),

    (5.0,  2, "DISTRACTION (PHONE)!"),
    (5.0,  0, "NORMAL DRIVING"),
    (5.0,  2, "DISTRACTION (LOOKING AT SIDEWAYS)!"),
    
    (3.0,  0, "END OF DATA COLLECTION!")
]

def _label_text(label: int) -> str: 
    """
     Helper function to get the instruction text for a given label ID.
     Args:
         label (int): The label ID for which to retrieve the instruction text.
    """
    return {
        0: "NORMAL DRIVING",
        1: "SLEEP ATTACK (CLOSE EYES)!",
        2: "DISTRACTION (PHONE)!",
        3: "YAWN NOW!",
    }.get(label, "")

def build_balanced_timeline(samples_per_label: int = 5, event_duration: float = 4.0, normal_duration: float = 5.0, shuffle_order: bool = False) -> list:
    """ Builds a balanced timeline for data collection based on the specified parameters.
     Args:
         samples_per_label (int): Number of repetitions for each label (1, 2, 3).
         event_duration (float): Duration in seconds for each event segment.
         normal_duration (float): Duration in seconds for the 'normal' segments between events.
         shuffle_order (bool): Whether to shuffle the order of labels for each repetition.
    """
    timeline = [(5.0, 0, "GET READY...")]
    labels = [1, 2, 3]
    for r in range(samples_per_label):
        order = labels.copy()
        if shuffle_order:
            random.shuffle(order)
        for lbl in order:
            timeline.append((event_duration, lbl, _label_text(lbl)))
            timeline.append((normal_duration, 0, _label_text(0)))
    timeline.append((3.0, 0, "END OF DATA COLLECTION!"))
    return timeline

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Auto Collector — balanced teleprompter for data collection")
    parser.add_argument("--samples-per-label", type=int, default=0, help="Number of repetitions for each label (0 = uses hardcoded TIMELINE)")
    parser.add_argument("--event-duration", type=float, default=4.0, help="Duration (s) of each event (eg. yawn)")
    parser.add_argument("--normal-duration", type=float, default=5.0, help="Duration (s) of 'normal' segments between events")
    parser.add_argument("--shuffle", action="store_true", help="Shuffle the order of labels for each repetition")
    parser.add_argument("--skip-missing", action="store_true", help="Skip (do not log) frames where the face is not detected")
    parser.add_argument("--min-frames-per-event", type=int, default=12, help="Minimum number of frames with face detected to collect for each event")
    parser.add_argument("--max-extension-multiplier", type=float, default=2.0, help="Maximum multiplier of the event duration when extending to collect enough frames")
    return parser.parse_args()

def initialize_camera(camera_index: int, width: int, height: int, fps: int) -> cv2.VideoCapture:
    """ Initializes the webcam with the specified parameters and returns the VideoCapture object."""
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        print("[ERROR] Could not open webcam.")
        sys.exit(1)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, fps)
    return cap

def preprocess_frame(frame: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """ Resizes the frame to the target dimensions and converts it from BGR to RGB color space.
    Args:
        frame (np.ndarray): The original frame captured from the webcam in BGR format.
    """
    frame_bgr = cv2.resize(frame, (config.FRAME_WIDTH, config.FRAME_HEIGHT), interpolation=cv2.INTER_AREA)
    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    return frame_bgr, frame_rgb

def release_resources(cap: cv2.VideoCapture, detector: FaceMeshDetector) -> None:
    """ Releases the webcam and closes any OpenCV windows."""
    cap.release()
    detector.close()
    cv2.destroyAllWindows()

def draw_centered_text(img, text, font=cv2.FONT_HERSHEY_DUPLEX, scale=1.0, thickness=2, color=(0, 0, 255)):
    # Calculate text size for centering
    text_size = cv2.getTextSize(text, font, scale, thickness)[0]
    text_x = (img.shape[1] - text_size[0]) // 2
    text_y = (img.shape[0] + text_size[1]) // 2
    
    cv2.putText(img, text, (text_x, text_y), font, scale, (0, 0, 0), thickness + 3, cv2.LINE_AA)
    cv2.putText(img, text, (text_x, text_y), font, scale, color, thickness, cv2.LINE_AA)

def main() -> None:
    print("==========================================================")
    print(" AUTO-COLLECTOR TELEPROMPTER STARTED")
    print(" Get in position and follow the instructions on screen!")
    print("==========================================================")

    cap = initialize_camera(config.CAMERA_INDEX, config.FRAME_WIDTH, config.FRAME_HEIGHT, config.FRAME_RATE_TARGET)
    detector = FaceMeshDetector(static_image_mode=False, max_num_faces=1, refine_landmarks=True)
    
    # Initialize the logger. We don't lock the label because the script will change it.
    session_logger = SessionLogger(label_override=None)

    # Verify CLI arguments for balanced timeline
    args = parse_args()
    if args.samples_per_label and args.samples_per_label > 0:
        timeline = build_balanced_timeline(samples_per_label=args.samples_per_label,
                                           event_duration=args.event_duration,
                                           normal_duration=args.normal_duration,
                                           shuffle_order=args.shuffle)
    else:
        timeline = TIMELINE

    # Calculate total timeline duration
    total_duration = sum([item[0] for item in timeline])
    
    # Initialize counters as in main.py original (needed for logging, even if no alarms sound here)
    ear_consec_counter = 0
    mar_consec_counter = 0
    distraction_consec_counter = 0
    fatigue_alarm_active = False
    yawn_alarm_active = False
    distraction_alarm_active = False

    print("[INFO] Press 'q' to exit early.")

    # Counters for summary
    frames_logged_per_label = {0:0,1:0,2:0,3:0}
    frames_skipped_missing = 0
    
    # Start timer
    start_time = time.time()

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame_bgr, frame_rgb = preprocess_frame(frame)
            landmarks = detector.get_landmarks(frame_rgb=frame_rgb, width=config.FRAME_WIDTH, height=config.FRAME_HEIGHT)
            face_detected = landmarks is not None

            # Base feature calculation for the log
            ear_left = ear_right = ear_mean = mar_val = roll = pitch = yaw = 0.0
            gaze_vert_avg = gaze_horiz_avg = 0.5
            
            if face_detected:
                ear_left, ear_right, ear_mean = detector.calculate_ear(landmarks)
                mar_val = detector.calculate_mar(landmarks)
                roll, pitch, yaw = detector.compute_head_pose(landmarks, config.FRAME_WIDTH, config.FRAME_HEIGHT)
                gaze_vert_avg, gaze_horiz_avg = detector.compute_gaze(landmarks)

            # --- TELEPROMPTER LOGIC ---
            elapsed_time = time.time() - start_time
            
            current_label = 0
            instruction_text = ""
            time_accumulator = 0.0
            
            # Find which step we are in
            step_found = False
            for duration, label, text in timeline:
                time_accumulator += duration
                if elapsed_time < time_accumulator:
                    current_label = label
                    instruction_text = text
                    step_found = True
                    # Draw the current step progress bar
                    step_progress = 1.0 - ((time_accumulator - elapsed_time) / duration)
                    cv2.rectangle(frame_bgr, (0, config.FRAME_HEIGHT - 10), (int(config.FRAME_WIDTH * step_progress), config.FRAME_HEIGHT), (0, 255, 0), -1)
                    break
            
            if not step_found:
                print("\n[INFO] Timeline completed! Data collection finished.")
                break

            # Set label automatically in logger
            session_logger.set_label(current_label)

            # --- GEOMETRIC APPROACH (APPROACH 1) ---
            # Calculate the response of the Geometric Approach in real time
            # to save it in the CSV and be able to compare it with the ML.
            if face_detected:
                # Fatigue
                if ear_mean < config.EAR_THRESHOLD:
                    ear_consec_counter += 1
                    if ear_consec_counter >= config.EAR_CONSEC_FRAMES:
                        fatigue_alarm_active = True
                else:
                    ear_consec_counter = 0
                    fatigue_alarm_active = False

                # Yawn
                if mar_val > config.MAR_THRESHOLD:
                    mar_consec_counter += 1
                    if mar_consec_counter >= config.MAR_CONSEC_FRAMES:
                        yawn_alarm_active = True
                else:
                    mar_consec_counter = 0
                    yawn_alarm_active = False

                # Distraction
                is_head_distracted = (abs(yaw) > config.YAW_THRESHOLD or abs(roll) > config.ROLL_THRESHOLD or pitch < config.PITCH_THRESHOLD)
                is_compensating = False
                if yaw > config.YAW_THRESHOLD and gaze_horiz_avg < 0.25: is_compensating = True
                elif yaw < -config.YAW_THRESHOLD and gaze_horiz_avg > 0.75: is_compensating = True
                elif pitch < config.PITCH_THRESHOLD and gaze_vert_avg < 0.35: is_compensating = True
                
                is_distracted = (is_head_distracted and not is_compensating) or (gaze_vert_avg > config.GAZE_DOWN_THRESHOLD)
                if is_distracted:
                    distraction_consec_counter += 1
                    if distraction_consec_counter >= config.DISTRACTION_CONSEC_FRAMES:
                        distraction_alarm_active = True
                else:
                    distraction_consec_counter = max(0, distraction_consec_counter - 2)
                    if distraction_consec_counter == 0:
                        distraction_alarm_active = False
            else:
                ear_consec_counter = 0
                mar_consec_counter = 0
                distraction_consec_counter = 0
                fatigue_alarm_active = False
                yawn_alarm_active = False
                distraction_alarm_active = False

            # Draw the GIANT instruction in the center of the screen
            color = (0, 255, 0) if current_label == 0 else (0, 0, 255)
            draw_centered_text(frame_bgr, instruction_text, scale=1.2, color=color)

            # Global timer in the top left
            cv2.putText(frame_bgr, f"Tempo: {elapsed_time:.1f} / {total_duration:.1f} s", (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(frame_bgr, f"REC Label: {current_label}", (15, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

            # Show frame
            cv2.imshow("Auto-Collector Teleprompter", frame_bgr)

            # --- LOGGING ---
            # Compute which timeline step we are in (recompute index and step info)
            # We'll find the active step index and the elapsed within it.
            t_acc = 0.0
            active_step_idx = 0
            active_step_elapsed = 0.0
            for idx, (duration, label, text) in enumerate(timeline):
                t_acc += duration
                if elapsed_time < t_acc:
                    active_step_idx = idx
                    # elapsed since start of this step
                    active_step_elapsed = duration - (t_acc - elapsed_time)
                    break

            # Initialize per-event tracking if not present
            if not hasattr(main, '_event_state'):
                # store for each event index: collected_face_frames, start_time, base_duration, extension_deadline
                main._event_state = {}

            event_state = main._event_state.get(active_step_idx)
            duration, label_at_step, _ = timeline[active_step_idx]

            if event_state is None:
                # create state
                extension_limit = duration * args.max_extension_multiplier
                main._event_state[active_step_idx] = {
                    'collected_face_frames': 0,
                    'start_time': time.time() - (active_step_elapsed),
                    'base_duration': duration,
                    'extension_limit': extension_limit,
                }
                event_state = main._event_state[active_step_idx]

            # Decide whether to log this frame
            do_log = True
            if args.skip_missing and not face_detected:
                do_log = False

            if do_log:
                session_logger.log_frame(
                    face_detected=face_detected,
                    ear_left=ear_left, ear_right=ear_right, ear_mean=ear_mean,
                    mar=mar_val, roll=roll, pitch=pitch, yaw=yaw,
                    gaze_vert=gaze_vert_avg, gaze_horiz=gaze_horiz_avg,
                    ear_consec=ear_consec_counter, mar_consec=mar_consec_counter, distraction_consec=distraction_consec_counter,
                    fatigue_alarm=fatigue_alarm_active, yawn_alarm=yawn_alarm_active, distraction_alarm=distraction_alarm_active
                )
                frames_logged_per_label[current_label] = frames_logged_per_label.get(current_label, 0) + 1
                # count face-detected frames per event (only if face_detected True)
                if face_detected:
                    event_state['collected_face_frames'] += 1
            else:
                frames_skipped_missing += 1

            # If current event elapsed >= base duration but we haven't collected
            # min frames yet, and we haven't exceeded extension limit, then
            # artificially extend by sleeping a small amount and continuing.
            min_needed = args.min_frames_per_event
            if active_step_elapsed >= duration:
                # event nominally finished — check collected
                collected = event_state['collected_face_frames']
                if collected < min_needed:
                    # allowed remaining extension time
                    elapsed_since_start = time.time() - event_state['start_time']
                    if elapsed_since_start < event_state['extension_limit']:
                        # sleep a tiny bit to allow more frames (non-blocking for UI)
                        time.sleep(0.05)
                        main._event_state[active_step_idx]['start_time'] -= 0.05
                        continue
                    else:
                        pass

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break

    except KeyboardInterrupt:
        pass
    finally:
        session_logger.close()
        release_resources(cap, detector)
        # Print summary
        print("\n[AUTO-COLLECTOR] SUMMARY:")
        total_logged = sum(frames_logged_per_label.values())
        print(f"  Total frames logged: {total_logged}")
        for k,v in frames_logged_per_label.items():
            print(f"    Label {k}: {v} frames")
        print(f"  Frames skipped due to missing face (skip_missing=True): {frames_skipped_missing}")

if __name__ == "__main__":
    main()
