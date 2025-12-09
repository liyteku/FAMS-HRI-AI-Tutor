# FAMS-HRI-AI-Tutor

**A NYU Flexible AI-enabled Mechatronic Systems Lab (FAMS) HRI Project by Lewis Zhao and Ringo Chen**

A computer vision-based AI tutoring system that analyzes student engagement (understanding, distraction, confusion) in real-time and generates personalized AI feedback reports at the end of the session.

## Key Features

*   **Real-time State Monitoring**:
    *   **Understanding**: Detects nodding gestures.
    *   **Distraction**: Detects when gaze shifts away from the screen.
    *   **Confusion**: Detects frowning (brow-eye distance) and prolonged staring/inactivity.
    *   **Interaction**: Detects mouth movements (surprise or desire to speak).
*   **Smart Calibration**: Performs a 5-second face calibration on startup to adapt to individual facial features.
*   **Lesson Progress**: Displays lesson subtitles and progress percentage in real-time.
*   **AI Summary Report**: Uses Google Gemini API to analyze session logs and generate targeted learning advice upon completion.

## Installation

1.  **Clone the Repository**:
    ```bash
    git clone https://github.com/liyteku/FAMS-HRI-AI-Tutor.git
    cd FAMS-HRI-AI-Tutor
    ```

2.  **Install Dependencies**:
    Ensure you have Python 3.8+ installed, then run:
    ```bash
    pip install -r requirements.txt
    ```

3.  **Configure API Key**:
    *   Copy the example config:
        ```bash
        cp .env.example .env
        ```
    *   Open `.env` and enter your Google Gemini API Key (`GEMINI_API_KEY=...`).
    *   *Note: The app will run without a key, but the final AI report will be skipped.*

## Usage

1.  **Run the Application**:
    ```bash
    python main.py
    ```

2.  **Controls**:
    *   **Calibrate (Press 'c')**: After starting, press **'c'** to begin calibration. Keep your face neutral and look at the screen for 5 seconds.
    *   **Start (Press 's')**: Once calibration is complete, follow the on-screen prompt and press **'s'** to start the lesson.
    *   **Learn**: Watch the subtitles at the bottom of the screen.
    *   **Quit (Press 'q')**: Press **'q'** at any time to end the session. The AI report will be generated and printed to the console.

## File Structure

*   `main.py`: Main entry point of the application.
*   `lesson.txt`: Lesson script file. You can modify this to change the content of the lesson.
*   `detectors/`: Contains code for face detection and feature extraction.
*   `logic/`: Contains logic for state analysis, session management, and Gemini API integration.
