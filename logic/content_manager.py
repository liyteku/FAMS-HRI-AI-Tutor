class ContentManager:
    def __init__(self, file_path="lesson.txt"):
        self.script = []
        self.load_content(file_path)
        
        # Calculate duration based on the last timestamp + some buffer (e.g. 10 seconds)
        if self.script:
            self.duration = self.script[-1][0] + 10
        else:
            self.duration = 60

    def load_content(self, file_path):
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                        
                    # expected format: 00:00:00 $ Content
                    if ' $ ' in line:
                        time_str, content = line.split(' $ ', 1)
                        seconds = self._parse_time(time_str)
                        self.script.append((seconds, content))
        except FileNotFoundError:
            print(f"Error: Lesson file {file_path} not found.")
            # Fallback (empty or default)
            self.script = []

    def _parse_time(self, time_str):
        """Converts HH:MM:SS to total seconds"""
        parts = time_str.split(':')
        if len(parts) == 3:
            h, m, s = map(int, parts)
            return h * 3600 + m * 60 + s
        return 0

    def get_current_content(self, elapsed_time):
        """
        Returns the content text for the current timestamp.
        """
        if elapsed_time > self.duration:
            return "End of Lesson"
        
        current_text = ""
        # Find the latest content that started before or at elapsed_time
        for start_time, text in self.script:
            if elapsed_time >= start_time:
                current_text = text
            else:
                # Script is sorted by time, so we can stop early
                break
        return current_text
