# Technical Assessment Projects

This repo contains two small applications:

1) **Audio Transcription** with Faster Whisper  
2) **Vehicle Counting** with YOLOv8 detection and Deep SORT tracking

Both are written in Python and designed to run locally in a virtual environment.

---

## 1. Approach

### 1.1 Transcription (Faster Whisper)
- Load a Faster Whisper model and transcribe an MP3 file.
- Use a short bilingual prompt so Mandarin is transcribed as Chinese characters while English words are kept as spoken.
- Enable voice activity detection to skip silence and speed up inference.
- Format segments with timecodes into `.srt`.

### 1.2 Vehicle Counting (YOLOv8 + Deep SORT)
- Use YOLOv8 to detect vehicles per frame.
- Restrict detections to a polygonal Region of Interest covering the road to reduce false positives.
- Feed detections to Deep SORT for stable multi-object tracking across frames.
- Draw a vertical tripwire and increment counts when a track’s center crosses from one side to the other.
- Show live HUD with totals and direction counts.

---

## 2. Technologies and Tools

| Component | Purpose |
| --- | --- |
| Python 3.10+ | Programming language |
| OpenCV (`cv2`) | Video IO and drawing overlays |
| NumPy | Array math |
| Ultralytics YOLOv8 | Vehicle detection on each frame |
| Deep SORT Realtime | Multi-object tracking with stable IDs |
| yt-dlp | Optional download of the input video from YouTube |
| Faster Whisper | Fast Whisper inference for transcription |
| pathlib | File path utilities for the transcription script |
| SRT format | Subtitle export for transcription output |

---


## 3. Steps to Reproduce

### Prerequisites
- Python 3.10 or newer
- pip (Python package manager)
- A `.mp3` audio file (e.g., `Sample_Audio.mp3`)

1. Firstly download the files or clone the repository, then activate the virtual environment.
2. Then install the dependancies with "pip install -r requirements.txt"
3. Run scripts python transcribe.py or python problem1.py
