import os
import time
import requests
import streamlit as st
from pydub import AudioSegment

DOWNLOAD_DIR = "downloads"
os.makedirs(DOWNLOAD_DIR, exist_ok=True)


def _get_supadata_key() -> str:
    key = os.getenv("SUPADATA_API_KEY")
    if not key:
        try:
            key = st.secrets.get("SUPADATA_API_KEY")
        except Exception:
            key = None
    if not key or not str(key).strip():
        raise ValueError(
            "SUPADATA_API_KEY is missing! Add SUPADATA_API_KEY = \"your_key\" in Streamlit Secrets (or .env locally) and reboot."
        )
    return str(key).strip()


def get_youtube_transcript(url: str) -> str:
    api_key = _get_supadata_key()
    endpoint = "https://api.supadata.ai/v1/transcript"
    headers = {"x-api-key": api_key}

    response = requests.get(
        endpoint,
        headers=headers,
        params={"url": url, "text": "true"},
        timeout=30,
    )

    if response.status_code == 202:
        job_id = response.json().get("jobId")
        if not job_id:
            raise ValueError("Supadata started a job but returned no jobId.")
        for _ in range(30):
            time.sleep(2)
            poll = requests.get(f"{endpoint}/{job_id}", headers=headers, timeout=30)
            poll.raise_for_status()
            data = poll.json()
            status = data.get("status")
            if status == "completed":
                content = data.get("content", "")
                if isinstance(content, list):
                    return " ".join(s.get("text", "") for s in content).strip()
                return content.strip()
            if status == "failed":
                raise ValueError(data.get("error", "Supadata transcript generation failed."))
        raise TimeoutError("Timed out waiting for Supadata transcript.")

    if response.status_code != 200:
        raise ValueError(f"Supadata API error ({response.status_code}): {response.text}")

    data = response.json()
    content = data.get("content", "")
    if isinstance(content, list):
        content = " ".join(item.get("text", "") for item in content)
    transcript = content.strip()
    if not transcript:
        raise ValueError("No transcript found for this YouTube video.")
    return transcript


def convert_to_wav(input_path: str) -> str:
    output_path = os.path.splitext(input_path)[0] + "_converted.wav"
    audio = AudioSegment.from_file(input_path)
    audio = audio.set_channels(1).set_frame_rate(16000)
    audio.export(output_path, format="wav")
    return output_path


def chunk_audio(wav_path: str, chunk_minutes: int = 10) -> list:
    audio = AudioSegment.from_wav(wav_path)
    audio = audio.set_channels(1).set_frame_rate(16000)
    chunk_ms = chunk_minutes * 60 * 1000

    chunks = []
    for i, start in enumerate(range(0, len(audio), chunk_ms)):
        chunk = audio[start : start + chunk_ms]
        chunk_path = f"{os.path.splitext(wav_path)[0]}_chunk_{i}.wav"
        chunk.export(chunk_path, format="wav")
        chunks.append(chunk_path)

    return chunks


def process_input(source: str) -> list:
    wav_path = convert_to_wav(source)
    return chunk_audio(wav_path)