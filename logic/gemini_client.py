from google import genai
import os

class GeminiClient:
    def __init__(self, api_key):
        if api_key:
            self.client = genai.Client(api_key=api_key)
            self.model_id = 'gemini-2.5-flash'
            self.enabled = True
        else:
            self.client = None
            self.enabled = False

    def generate_report(self, session_logs):
        """
        Generates a personalized report based on session logs.
        """
        if not self.enabled:
            return "AI Report Skipped (No API Key provided)."

        if not session_logs:
            return "No data recorded for this session."

        # Format logs for the prompt
        log_text = ""
        for log in session_logs:
            log_text += f"- Time: {log['time']:.1f}s | State: {log['state']} | Content: {log['content']}\n"

        prompt = f"""
        You are an AI Tutor Assistant. A student has just finished a video lesson.
        Below are the logs of their behavior during the session. 
        
        Logs:
        {log_text}
        
        Please generate a personalized overview for the student.
        1. Identify the specific topics they struggled with (Confusion/Distraction).
        2. Provide a brief explanation of those topics to reinforce learning.
        3. Give a friendly tip for their next session.
        
        Keep the tone encouraging but educational.
        """
        
        try:
            response = self.client.models.generate_content(
                model=self.model_id,
                contents=prompt
            )
            return response.text
        except Exception as e:
            return f"Error generating report: {e}"
