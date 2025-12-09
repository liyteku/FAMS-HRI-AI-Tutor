import time

class SessionManager:
    def __init__(self, content_manager):
        self.content_manager = content_manager
        self.start_time = None
        self.is_paused = False
        self.pause_start_time = 0
        self.total_pause_duration = 0
        
        # Logs: list of {"time": float, "state": str, "content": str}
        self.logs = []
        
        # Distraction tracking
        self.distraction_start = None
        self.pause_threshold = 5.0 # Pause if distracted for 5 seconds
        
        # Logging control
        self.last_state = None
        self.last_log_time = 0

    def start_session(self):
        self.start_time = time.time()
        self.logs = []
        print("Session Started")

    def update(self, current_state):
        if self.start_time is None:
            return "NOT_STARTED", ""

        if self.is_paused:
            return "PAUSED", "Session Paused - Student Distracted"

        # Calculate elapsed time (video time)
        current_time = time.time()
        elapsed_time = current_time - self.start_time - self.total_pause_duration
        
        # Get content
        content = self.content_manager.get_current_content(elapsed_time)
        
        # Log events
        # 1. State Change
        if current_state != self.last_state:
            self.logs.append({
                "time": elapsed_time,
                "state": current_state,
                "content": content
            })
            self.last_state = current_state
            self.last_log_time = elapsed_time

        # 2. Periodic Log (every 5 seconds) to keep track of duration/persistence
        elif current_time - self.last_log_time > 5.0:
             self.logs.append({
                "time": elapsed_time,
                "state": current_state,
                "content": content
            })
             self.last_log_time = elapsed_time

        # Check for auto-pause (Logic depends on PERSISTENT negative state)
        if current_state in ["DISTRACTED", "CONFUSED", "NO_FACE"]:
             if self.distraction_start is None:
                self.distraction_start = current_time
             elif current_time - self.distraction_start > self.pause_threshold:
                self.pause_session()
                return "PAUSED", "Session Paused - Please Focus"
        else:
             self.distraction_start = None

        return "RUNNING", content

    def pause_session(self):
        if not self.is_paused:
            self.is_paused = True
            self.pause_start_time = time.time()
            print("Session Paused")

    def resume_session(self):
        if self.is_paused:
            self.is_paused = False
            self.total_pause_duration += (time.time() - self.pause_start_time)
            self.distraction_start = None # Reset distraction timer
            print("Session Resumed")

    def get_progress(self):
        """Returns the progress percentage (0-100)."""
        if self.start_time is None:
            return 0.0
        
        current_time = time.time()
        elapsed_time = current_time - self.start_time - self.total_pause_duration
        
        duration = self.content_manager.duration
        if duration == 0:
            return 0.0
            
        progress = (elapsed_time / duration) * 100
        return min(100.0, max(0.0, progress))

    def get_logs(self):
        return self.logs
