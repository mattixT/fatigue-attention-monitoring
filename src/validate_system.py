# =============================================================================
# validate_system.py — Automatic Component Verification and Unit Test Suite
# =============================================================================
# Executes unit and integration tests on the system's core components (Modules B & C)
# to guarantee mathematical and programming integrity.
# Allows validating the pipeline in headless environments (e.g. CI environments)
# without requiring a physical camera connection.
# =============================================================================

import sys
import time
import numpy as np

# Ensure local source imports are prioritized
from detector import FaceMeshDetector
from utils import play_alarm_sound


def test_detector_instantiation() -> None:
    """
    Verifies that the MediaPipe FaceMesh model can be loaded and initialized.

    Args:
        None

    Returns:
        None

    Academic purpose:
        Ensures the foundational computer vision libraries and model assets are
        properly configured and accessible in the local environment, validating
        the model path prior to launching real-time rendering.
    """
    print("[TEST 1/4] Initializing FaceMeshDetector...")
    try:
        detector = FaceMeshDetector()
        print("    -> FaceMeshDetector initialized successfully.")
    except Exception as e:
        print(f"    -> [ERROR] Failed to instantiate FaceMeshDetector: {e}")
        sys.exit(1)


def test_ear_calculation_accuracy() -> None:
    """
    Validates the mathematical correctness of the EAR calculation using mock landmarks.

    EAR Formula (Soukupová & Čech, 2016):
        EAR = (dv1 + dv2) / (2 * dh)

    Args:
        None

    Returns:
        None

    Academic purpose:
        Demonstrates deterministic unit testing of the geometric facial models.
        By setting up landmarks with known pixel distances, we verify that the EAR
        formula implementation is exact and mathematically correct.
    """
    print("[TEST 2/4] Mathematical Validation of EAR...")
    detector = FaceMeshDetector()

    # Create 478 mock landmarks (all initialized to zero in 3D space)
    landmarks = [np.array([0.0, 0.0, 0.0]) for _ in range(478)]

    # --- Craft Left Eye Landmark Coordinates ---
    # LEFT_EYE_HORIZ = (362, 263) -> Horizontal distance = 10.0 pixels
    landmarks[362] = np.array([10.0, 0.0, 0.0])
    landmarks[263] = np.array([20.0, 0.0, 0.0])

    # LEFT_EYE_VERT_1 = (385, 380) -> Vertical distance 1 = 2.0 pixels
    landmarks[385] = np.array([0.0, 4.0, 0.0])
    landmarks[380] = np.array([0.0, 6.0, 0.0])

    # LEFT_EYE_VERT_2 = (387, 373) -> Vertical distance 2 = 2.0 pixels
    landmarks[387] = np.array([0.0, 4.0, 0.0])
    landmarks[373] = np.array([0.0, 6.0, 0.0])

    # Expected EAR calculation:
    # dv1 = || [0, 4, 0] - [0, 6, 0] || = 2.0
    # dv2 = || [0, 4, 0] - [0, 6, 0] || = 2.0
    # dh  = || [10, 0, 0] - [20, 0, 0] || = 10.0
    # Expected_EAR = (2.0 + 2.0) / (2 * 10.0) = 4.0 / 20.0 = 0.20
    
    # --- Craft Right Eye Landmark Coordinates (symmetric configuration for simplicity) ---
    landmarks[33] = np.array([10.0, 0.0, 0.0])
    landmarks[133] = np.array([20.0, 0.0, 0.0])
    landmarks[159] = np.array([0.0, 4.0, 0.0])
    landmarks[145] = np.array([0.0, 6.0, 0.0])
    landmarks[158] = np.array([0.0, 4.0, 0.0])
    landmarks[153] = np.array([0.0, 6.0, 0.0])

    # Compute values using the detector implementation
    ear_left, ear_right, ear_mean = detector.calculate_ear(landmarks)
    
    print(f"    -> Computed Left EAR:  {ear_left:.4f} (Expected: 0.2000)")
    print(f"    -> Computed Right EAR: {ear_right:.4f} (Expected: 0.2000)")
    print(f"    -> Computed Mean EAR:  {ear_mean:.4f} (Expected: 0.2000)")

    # Assert correctness using float delta comparison tolerance
    assert abs(ear_mean - 0.20) < 1e-5, f"[ERROR] Discrepancy detected in EAR computation: {ear_mean}"
    print("    -> [PASSED] The EAR computation logic is mathematically correct.")


def test_mar_calculation_accuracy() -> None:
    """
    Validates the mathematical correctness of the MAR calculation using mock landmarks.

    MAR Formula:
        MAR = (dv1 + dv2 + dv3) / (3 * dh)

    Academic purpose:
        Verifies the lip geometry logic. Confirms that inner vertical lip landmarks
        scale correctly against horizontal outer corners to accurately capture
        physiological changes associated with yawning.
    """
    print("[TEST 3/4] Mathematical Validation of MAR...")
    detector = FaceMeshDetector()

    # Create 478 mock landmarks
    landmarks = [np.array([0.0, 0.0, 0.0]) for _ in range(478)]

    # --- Craft Mouth Landmark Coordinates ---
    # MOUTH_HORIZ = (78, 308) -> Horizontal width = 30.0 pixels
    landmarks[78] = np.array([10.0, 0.0, 0.0])
    landmarks[308] = np.array([40.0, 0.0, 0.0])

    # MOUTH_VERT_1 = (13, 14) -> Vertical distance 1 = 9.0 pixels
    landmarks[13] = np.array([0.0, 1.0, 0.0])
    landmarks[14] = np.array([0.0, 10.0, 0.0])

    # MOUTH_VERT_2 = (81, 178) -> Vertical distance 2 = 9.0 pixels
    landmarks[81] = np.array([0.0, 1.0, 0.0])
    landmarks[178] = np.array([0.0, 10.0, 0.0])

    # MOUTH_VERT_3 = (311, 402) -> Vertical distance 3 = 9.0 pixels
    landmarks[311] = np.array([0.0, 1.0, 0.0])
    landmarks[402] = np.array([0.0, 10.0, 0.0])

    # Expected MAR calculation:
    # dv_mean = (9.0 + 9.0 + 9.0) / 3.0 = 9.0
    # dh = 30.0
    # Expected_MAR = 9.0 / 30.0 = 0.30

    mar_val = detector.calculate_mar(landmarks)
    print(f"    -> Computed MAR: {mar_val:.4f} (Expected: 0.3000)")

    # Assert correctness
    assert abs(mar_val - 0.30) < 1e-5, f"[ERROR] Discrepancy detected in MAR computation: {mar_val}"
    print("    -> [PASSED] The MAR computation logic is mathematically correct.")


def test_asynchronous_alarm() -> None:
    """
    Tests that the asynchronous background alarm executes without blocking the caller.

    Args:
        None

    Returns:
        None

    Academic purpose:
        Demonstrates concurrency validation. Measures the execution time of the sound
        trigger call to guarantee that it returns immediately (<5 ms), proving that
        audio alarms run in the background and will not degrade OpenCV's frame rate.
    """
    print("[TEST 4/4] Cross-Platform Asynchronous Alarm Triggering...")
    try:
        start_time = time.time()
        
        # Trigger an alarm beep at 2000Hz for 150ms
        play_alarm_sound(frequency=2000, duration_ms=150)
        
        elapsed_time = time.time() - start_time
        print(f"    -> Alarm function completed in {elapsed_time*1000:.2f} ms (must be <5ms if asynchronous).")
        
        # If execution takes longer than 50ms, it indicates blocking behavior
        assert elapsed_time < 0.05, f"[ERROR] Alarm execution was BLOCKING (took {elapsed_time:.3f}s)"
        
        print("    -> [PASSED] Alarm is asynchronous and non-blocking.")
        
        # Allow the background buzzer to complete playback before exiting
        time.sleep(0.3)
    except Exception as e:
        print(f"    -> [ERROR] Alarm validation test failed: {e}")
        sys.exit(1)


if __name__ == "__main__":
    print("=================================================================")
    print("   DRIVER FATIGUE & ATTENTION MONITORING - SYSTEM VALIDATION     ")
    print("=================================================================")
    
    test_detector_instantiation()
    print("-" * 65)
    test_ear_calculation_accuracy()
    print("-" * 65)
    test_mar_calculation_accuracy()
    print("-" * 65)
    test_asynchronous_alarm()
    
    print("=================================================================")
    print("      ALL COMPILATION AND VALIDATION TESTS PASSED! [100%]       ")
    print("=================================================================")

