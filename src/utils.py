# =============================================================================
# utils.py — Cross-Platform Support Utilities and Resource Management
# =============================================================================
# Provides general-purpose utilities for the application, focusing on
# cross-platform compatibility (Windows / macOS) and efficient resource
# management.
#
# Alarm Logic: handled asynchronously via threading to prevent blocking
# the main OpenCV video rendering loop.
# =============================================================================

import sys
import platform
import subprocess
import threading
from pathlib import Path

# --- Global Variables and Locks for Thread Management ---

# A lock ensures safe synchronization of shared variables between threads.
# Prevents multiple threads from writing to or reading the alarm state concurrently.
_alarm_lock = threading.Lock()

# Boolean flag indicating whether an audio playback thread is currently active.
# Prevents overlapping or stacking multiple audio playbacks in parallel,
# which would consume system resources and cause unpleasant, distorted sound.
_alarm_active = False


def _play_sound_sync(frequency: int, duration_ms: int) -> None:
    """
    Synchronous helper function executed within a separate background thread.

    Detects the host operating system at runtime and executes the native audio command.

    Args:
        frequency (int): Beep audio frequency in Hz (used on Windows).
        duration_ms (int): Beep duration in milliseconds (used on Windows).

    Academic purpose:
        Demonstrates how to handle system-level hardware differences across operating
        systems (cross-platform abstractions) cleanly, isolating runtime OS-specific code.
    """
    global _alarm_active
    
    # Detect host operating system in real-time
    current_os = platform.system().lower()

    try:
        if "windows" in current_os:
            # On Windows, use the native winsound library.
            # winsound.Beep is synchronous and blocks the current thread for 'duration_ms'.
            import winsound
            winsound.Beep(frequency, duration_ms)
            
        elif "darwin" in current_os:
            # On macOS (Intel or Apple Silicon), execute the native 'afplay' utility.
            # Plays a standard system alert sound with high audibility.
            # Standard output and standard error are redirected to DEVNULL to keep the console clean.
            subprocess.run(
                ["afplay", "/System/Library/Sounds/Ping.aiff"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL
            )
            
        else:
            # On Linux or other POSIX systems, fallback to the ASCII Bell character '\a'.
            # Writing this special character triggers the terminal's default buzzer.
            sys.stdout.write('\a')
            sys.stdout.flush()
            
    except Exception as e:
        # Fallback to standard terminal buzzer if the native system audio call fails
        sys.stdout.write('\a')
        sys.stdout.flush()
        
    finally:
        # Release the lock and reset the active flag when playback completes synchronously.
        with _alarm_lock:
            _alarm_active = False


def play_alarm_sound(frequency: int = 2000, duration_ms: int = 300) -> None:
    """
    Starts asynchronous playback of an audio alert in a background thread.

    Verifies whether an alarm is already playing. If active, the new request
    is discarded to prevent stacking. If inactive, instantiates and starts a
    dedicated "daemon" thread for the audio beep, ensuring that the main OpenCV
    rendering loop stays fluid (>25 FPS).

    Args:
        frequency (int): Beep frequency in Hz. Default is 2000 Hz.
        duration_ms (int): Beep duration in milliseconds. Default is 300 ms.

    Academic purpose:
        Demonstrates the utility and necessity of multithreading in real-time systems.
        Without threading, blocking the execution for 300 ms on every frame would
        drop the frame rate to around 3 FPS, rendering real-time safety monitoring useless.
    """
    global _alarm_active

    # Thread-safe critical section: check and update active flag
    with _alarm_lock:
        if _alarm_active:
            # An alarm is already playing; discard the new request
            return
        # Set the flag to block concurrent playbacks
        _alarm_active = True

    # Create a separate thread to handle audio output in the background.
    # Setting daemon=True ensures that if the main process is closed,
    # the background audio threads are terminated immediately by the OS.
    alarm_thread = threading.Thread(
        target=_play_sound_sync,
        args=(frequency, duration_ms),
        daemon=True
    )
    
    # Start execution asynchronously
    alarm_thread.start()

