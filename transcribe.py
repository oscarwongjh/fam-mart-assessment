
from pathlib import Path
from faster_whisper import WhisperModel

# Fixed audio file
AUDIO_FILE = "Sample_Audio.mp3"
OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True, parents=True)
# Model configuration
MODEL_SIZE = "medium" # options: tiny, base, small, medium, large, but i use medium for computing time
DEVICE = "cpu" # options: "cpu", "cuda", "auto"
COMPUTE_TYPE = "auto"  # will be resolved to a supported numeric precision type

# Brief bilingual prompt
BILINGUAL_PROMPT = (
    "The speech is mostly Mandarin with some English words. Transcribe all Mandarin as Chinese characters and keep English words exactly as spoken."
)

def write_srt(segments_list, path: Path):
    def fmt(t):
        h = int(t // 3600); t -= h * 3600
        m = int(t // 60); s = t - m * 60
        return f"{h:02d}:{m:02d}:{s:06.3f}".replace(".", ",")
    lines = []
    for i, seg in enumerate(segments_list, 1):
        lines += [str(i), f"{fmt(seg.start)} --> {fmt(seg.end)}", seg.text.strip(), ""]
    path.write_text("\n".join(lines), encoding="utf-8")

def main():
    #give the audio file
    input_path = Path(AUDIO_FILE)
    if not input_path.exists():
        raise FileNotFoundError(f"Audio file not found: {input_path}")
    model = WhisperModel(MODEL_SIZE, device=DEVICE, compute_type=COMPUTE_TYPE)

    print("Transcribing MP3...")
    
    #gives whisper the audio file and its specific instructions as parameters
    segments_iter, info = model.transcribe(
        str(input_path),
        language=None,
        task="transcribe",
        vad_filter=True,
        beam_size=5,
        condition_on_previous_text=False,
        initial_prompt=BILINGUAL_PROMPT,
        temperature=0.2,
        compression_ratio_threshold=2.2,
        no_speech_threshold=0.5,
        log_prob_threshold=-0.8,
    )

    #Turn all the iterated segments into a list of them
    segments = list(segments_iter)
    srt_out = OUTPUT_DIR / "transcript.srt"

    if not segments:
        srt_out.write_text("", encoding="utf-8")
        print("\nDone. No speech segments detected.")
        print(f"SRT output: {srt_out}")
        return

    text = " ".join(seg.text.strip() for seg in segments)
    write_srt(segments, srt_out)

    print("\nDone.")
    print(f"SRT output: {srt_out}")

if __name__ == "__main__":
    main()