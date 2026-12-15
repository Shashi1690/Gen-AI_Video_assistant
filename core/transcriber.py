import os
from dotenv import load_dotenv
from groq import Groq
from pydub import AudioSegment

load_dotenv()


def get_groq_client() -> Groq:
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError("GROQ_API_KEY is not set in environment / .env")
    return Groq(api_key=api_key)


def _prepare_mp3(chunk_path: str) -> str:
    audio = AudioSegment.from_file(chunk_path)
    mp3_path = f"{os.path.splitext(chunk_path)[0]}_groq.mp3"
    audio.export(mp3_path, format="mp3", bitrate="64k")
    return mp3_path


def transcribe_chunk(chunk_path: str, language: str = "english") -> str:
    client = get_groq_client()
    mp3_path = _prepare_mp3(chunk_path)

    try:
        with open(mp3_path, "rb") as audio_file:
            if language.lower() == "hinglish":
                response = client.audio.translations.create(
                    file=(os.path.basename(mp3_path), audio_file.read()),
                    model="whisper-large-v3",
                    response_format="text",
                )
            else:
                response = client.audio.transcriptions.create(
                    file=(os.path.basename(mp3_path), audio_file.read()),
                    model="whisper-large-v3-turbo",
                    language="en",
                    response_format="text",
                )
        return response.strip() if isinstance(response, str) else response.text.strip()
    finally:
        if os.path.exists(mp3_path):
            os.remove(mp3_path)


def transcribe_all(chunks: list, language: str = "english") -> str:
    full_transcript = ""
    mode = (
        "Groq Whisper v3 (Hinglish -> English)"
        if language.lower() == "hinglish"
        else "Groq Whisper v3 Turbo (English)"
    )
    print(f"Using {mode} for transcription.")

    for i, chunk in enumerate(chunks):
        print(f"Transcribing chunk {i + 1}/{len(chunks)}...")
        text = transcribe_chunk(chunk, language=language)
        full_transcript += text + " "

    print("Transcription complete.")
    return full_transcript.strip()