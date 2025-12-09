import time
import numpy as np
from collections import deque

class TutorBrain:
    def __init__(self):
        self.pitch_buffer = deque(maxlen=30)  # Store last 30 frames of pitch
        self.yaw_buffer = deque(maxlen=30)
        self.state = "NEUTRAL"
        self.last_state_change = time.time()
        self.nod_threshold = 5.0  # Degrees of movement to consider a nod
        
        # Calibration & Advanced Confusion
        self.calibrating = False
        self.calibration_complete = False
        self.start_time = 0 # Will be set on calibration start
        self.calibration_buffer = []
        self.baseline_brow_dist = None
        self.last_active_time = time.time()
        self.last_pitch = 0
        self.last_yaw = 0
        
    def start_calibration(self):
        self.calibrating = True
        self.calibration_complete = False
        self.calibration_buffer = []
        self.start_time = time.time()

    def update(self, pitch, yaw, roll, mouth_ratio=None, brow_ratio=None, brow_eye_dist=None):
        """
        Update the brain with new head pose data.
        """
        if pitch is None:
            return "NO_FACE"

        self.pitch_buffer.append(pitch)
        self.yaw_buffer.append(yaw)
        
        # Check for activity
        # If pitch or yaw changed significantly, update last_active_time
        if abs(pitch - self.last_pitch) > 2 or abs(yaw - self.last_yaw) > 2:
            self.last_active_time = time.time()
        
        if mouth_ratio is not None and mouth_ratio > 0.1:
            self.last_active_time = time.time()
            
        self.last_pitch = pitch
        self.last_yaw = yaw
        
        # Analyze patterns
        self.state = self._analyze_behavior(mouth_ratio, brow_ratio, brow_eye_dist)
        return self.state

    def _analyze_behavior(self, mouth_ratio, brow_ratio, brow_eye_dist):
        current_time = time.time()
        
        # 0. Calibration Phase (Explicit 5 seconds)
        if self.calibrating:
            elapsed = current_time - self.start_time
            if elapsed < 5:
                if brow_eye_dist is not None:
                    self.calibration_buffer.append(brow_eye_dist)
                return f"CALIBRATING ({5 - int(elapsed)}s)"
            else:
                self.calibrating = False
                self.calibration_complete = True
                # Calculate baseline
                if self.calibration_buffer:
                    self.baseline_brow_dist = np.mean(self.calibration_buffer)
                else:
                    self.baseline_brow_dist = 0.05 # Fallback
                return "CALIBRATION_DONE"
        
        if not self.calibration_complete:
            return "WAITING_FOR_CALIBRATION"
        
        # 1. Detect Mouth Interaction (High Priority)
        # This should be checked even if we don't have enough history for other gestures
        if mouth_ratio is not None:
            # Thresholds need tuning, but starting with:
            # > 0.5: Very wide open -> Surprise
            # 0.1 - 0.4: Slightly open -> Want to speak
            
            if mouth_ratio > 0.35:
                return "SURPRISE (Mouth Open)"
            elif mouth_ratio > 0.1:
                # To distinguish from just breathing, maybe check if it persists or is rhythmic?
                # For now, let's keep it simple as requested.
                return "WANT_TO_SPEAK (Mouth Moving)"

        if len(self.pitch_buffer) < 10:
            return "NEUTRAL"

        # 2. Detect Nodding (Understanding)
        # Check for rhythmic vertical movement (variance in pitch)
        pitch_arr = np.array(self.pitch_buffer)
        
        # Simple check: if we have high variance in pitch but low variance in yaw
        # It's likely a nod.
        # A real nod is Up-Down-Up-Down.
        # We can check if the max-min in the buffer is significant
        pitch_range = np.max(pitch_arr) - np.min(pitch_arr)
        
        if pitch_range > 10: # Significant vertical movement
            # Check if it's oscillatory (crossing the mean)
            mean_pitch = np.mean(pitch_arr)
            crossings = 0
            for i in range(1, len(pitch_arr)):
                if (pitch_arr[i-1] - mean_pitch) * (pitch_arr[i] - mean_pitch) < 0:
                    crossings += 1
            
            if crossings >= 2:
                self.last_active_time = time.time() # Nodding is activity
                return "UNDERSTANDING (Nodding)"

        # 3. Detect Distraction (Looking away)
        # If Yaw is significantly left or right
        current_yaw = self.yaw_buffer[-1]
        if abs(current_yaw) > 10:
            self.last_active_time = time.time() # Looking away is activity (though negative)
            return "DISTRACTED (Looking away)"

        # 4. Detect Confusion (Staring OR Frowning)
        
        # A. Time-based Staring (> 10s inactivity)
        if current_time - self.last_active_time > 10:
            return "CONFUSED (Staring - Inactive)"
            
        # B. Relative Frown Detection
        # If brow_eye_dist < 80% of baseline
        if brow_eye_dist is not None and self.baseline_brow_dist > 0:
            if brow_eye_dist < (0.8 * self.baseline_brow_dist):
                return "CONFUSED (Frowning)"

        return "NEUTRAL"
