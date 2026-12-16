import os
import sys
from faster_whisper import WhisperModel


def format_srt_time(seconds: float) -> str:
    """Converts seconds (e.g. 63.04) into SRT format (00:01:03,040)."""
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    milliseconds = int((seconds % 1) * 1000)
    # Safety fallback for rounding edge-cases (1000ms -> next second)
    if milliseconds == 1000:
        secs += 1
        milliseconds = 0
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{milliseconds:03d}"


def main():
    if len(sys.argv) < 2:
        print("Usage: python transcribe.py <path_to_audio_file>")
        sys.exit(1)

    audio_path = sys.argv[1]

    if not os.path.exists(audio_path):
        print(f"Error: The file '{audio_path}' could not be found.")
        sys.exit(1)

    print("Loading Whisper model into memory... (This may take a moment)")
    # Using "small" for good CPU speed. Swap with "medium" or "large-v3" for higher accuracy.
    model = WhisperModel("small", device="cpu", compute_type="int8")

    print(f"Processing '{audio_path}'...")
    segments, info = model.transcribe(audio_path, task="translate", beam_size=5)

    print(
        f"Detected language: '{info.language}' (Probability: {info.language_probability:.2f})"
    )

    # Setup the output file paths right next to the source audio
    base_name, _ = os.path.splitext(audio_path)
    output_txt_path = f"{base_name}_transcript.txt"
    output_srt_path = f"{base_name}.srt"

    print("Transcribing and generating subtitle markers...")

    with open(output_txt_path, "w", encoding="utf-8") as txt_file, open(
        output_srt_path, "w", encoding="utf-8"
    ) as srt_file:

        for i, segment in enumerate(segments, start=1):
            # 1. Format text line
            timestamp_txt = f"[{segment.start:.2f}s -> {segment.end:.2f}s]"
            txt_line = f"{timestamp_txt} {segment.text.strip()}\n"
            txt_file.write(txt_line)

            # 2. Format SRT block
            start_srt = format_srt_time(segment.start)
            end_srt = format_srt_time(segment.end)

            srt_block = (
                f"{i}\n"
                f"{start_srt} --> {end_srt}\n"
                f"{segment.text.strip()}\n\n"
            )
            srt_file.write(srt_block)

            # Print live progress to terminal
            print(f"[{start_srt} -> {end_srt}] {segment.text.strip()}")

    print(f"\nSuccess!")
    print(f"-> Transcript saved to: {output_txt_path}")
    print(f"-> Subtitles saved to:  {output_srt_path}")


if __name__ == "__main__":
    main()

