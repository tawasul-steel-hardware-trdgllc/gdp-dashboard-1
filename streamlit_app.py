import os
import re
from contextlib import contextmanager
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI
from requests import Session
from streamlit.errors import StreamlitSecretNotFoundError
from youtube_transcript_api import (
    NoTranscriptFound,
    TranscriptsDisabled,
    YouTubeTranscriptApi,
)


load_dotenv(dotenv_path=Path(__file__).with_name(".env"))


SUMMARY_MODEL = "gpt-4o-mini"


class TranscriptSession(Session):
    def __init__(self, verify_ssl=True):
        super().__init__()
        self.verify = verify_ssl

    def request(self, method, url, **kwargs):
        kwargs["verify"] = self.verify
        return super().request(method, url, **kwargs)


def get_config_value(key):
    """Read config from Streamlit Secrets first, then local .env/environment."""
    try:
        if key in st.secrets:
            return st.secrets[key]
    except StreamlitSecretNotFoundError:
        pass

    return os.getenv(key)


def get_openai_client():
    api_key = get_config_value("OPENAI_API_KEY")

    if not api_key:
        st.error("OPENAI_API_KEY is missing. Add it to .env locally or Streamlit Secrets when deployed.")
        return None

    return OpenAI(api_key=api_key)


def get_youtube_request_settings():
    http_proxy = get_config_value("YOUTUBE_PROXY_HTTP")
    https_proxy = get_config_value("YOUTUBE_PROXY_HTTPS")
    verify_ssl = str(get_config_value("YOUTUBE_VERIFY_SSL") or "true").lower() != "false"

    proxies = {}
    if http_proxy:
        proxies["http"] = http_proxy
    if https_proxy:
        proxies["https"] = https_proxy

    return proxies, verify_ssl


@contextmanager
def youtube_request_settings():
    proxies, verify_ssl = get_youtube_request_settings()
    original_request = Session.request

    def patched_request(session, method, url, **kwargs):
        kwargs["verify"] = verify_ssl

        if proxies:
            request_proxies = kwargs.get("proxies") or {}
            request_proxies.update(proxies)
            kwargs["proxies"] = request_proxies

        return original_request(session, method, url, **kwargs)

    Session.request = patched_request
    try:
        yield
    finally:
        Session.request = original_request


def create_youtube_transcript_api():
    """Create YouTubeTranscriptApi with optional ScraperAPI proxy settings."""
    proxies, verify_ssl = get_youtube_request_settings()
    http_client = TranscriptSession(verify_ssl=verify_ssl)

    if proxies:
        http_client.proxies.update(proxies)

    return YouTubeTranscriptApi(http_client=http_client)


def extract_video_id(value):
    """Accept either a YouTube URL or a raw 11-character video ID."""
    value = value.strip()

    if validate_video_id(value):
        return value

    parsed_url = urlparse(value)

    if parsed_url.hostname in {"youtu.be", "www.youtu.be"}:
        video_id = parsed_url.path.lstrip("/").split("/")[0]
        return video_id if validate_video_id(video_id) else None

    if parsed_url.hostname in {"youtube.com", "www.youtube.com", "m.youtube.com"}:
        if parsed_url.path == "/watch":
            video_id = parse_qs(parsed_url.query).get("v", [None])[0]
            return video_id if video_id and validate_video_id(video_id) else None

        if parsed_url.path.startswith("/embed/"):
            video_id = parsed_url.path.split("/embed/")[1].split("/")[0]
            return video_id if validate_video_id(video_id) else None

        if parsed_url.path.startswith("/shorts/"):
            video_id = parsed_url.path.split("/shorts/")[1].split("/")[0]
            return video_id if validate_video_id(video_id) else None

    match = re.search(r"(?:v=|youtu\.be/|embed/|shorts/)([A-Za-z0-9_-]{11})", value)
    return match.group(1) if match else None


def validate_video_id(video_id):
    """Validate YouTube video ID format."""
    return bool(re.match(r"^[A-Za-z0-9_-]{11}$", video_id or ""))


def get_youtube_transcript(video_id, language):
    """Fetch transcript directly from YouTube using optional proxy settings."""
    languages = [language, "en"] if language != "en" else ["en"]

    with youtube_request_settings():
        try:
            transcript = create_youtube_transcript_api().fetch(video_id, languages=languages)
        except TypeError:
            transcript = YouTubeTranscriptApi.get_transcript(video_id, languages=languages)

    transcript_parts = []
    for item in transcript:
        if isinstance(item, dict):
            text = item.get("text")
        else:
            text = getattr(item, "text", None)

        if text:
            transcript_parts.append(text)

    return " ".join(transcript_parts).strip()


def summarize_transcript(client, transcript_text):
    """Use OpenAI to create a bullet point summary."""
    prompt = f"""You are an expert at summarizing video content.

Create a comprehensive bullet point summary of the following YouTube video transcript.
Include the main points, key takeaways, and important details.
Write clearly for a beginner.

Video Transcript:
{transcript_text}

Bullet Point Summary:"""

    response = client.chat.completions.create(
        model=SUMMARY_MODEL,
        messages=[
            {"role": "user", "content": prompt},
        ],
        temperature=0.2,
    )

    return response.choices[0].message.content


def main():
    st.set_page_config(
        page_title="YouTube Video Summarizer",
        page_icon="YT",
        layout="centered",
    )

    st.title("YouTube Video Summarizer")
    st.subheader("Generate an AI bullet point summary from a YouTube transcript")

    with st.sidebar:
        st.header("Settings")
        language = st.text_input("Transcript language", value="en")
        st.markdown("Paste a full YouTube URL or an 11-character video ID.")

        with st.expander("Proxy status"):
            st.write("YOUTUBE_PROXY_HTTP set:", bool(get_config_value("YOUTUBE_PROXY_HTTP")))
            st.write("YOUTUBE_PROXY_HTTPS set:", bool(get_config_value("YOUTUBE_PROXY_HTTPS")))
            st.write("YOUTUBE_VERIFY_SSL:", get_config_value("YOUTUBE_VERIFY_SSL") or "true")

    client = get_openai_client()
    if client is None:
        st.stop()

    youtube_input = st.text_input(
        "YouTube URL or Video ID",
        placeholder="https://www.youtube.com/watch?v=...",
    )

    if st.button("Summarize Video", type="primary"):
        if not youtube_input.strip():
            st.warning("Please enter a YouTube URL or video ID.")
            st.stop()

        video_id = extract_video_id(youtube_input)

        if not video_id:
            st.error("Invalid YouTube URL or video ID.")
            st.stop()

        try:
            with st.spinner("Fetching transcript from YouTube..."):
                transcript_text = get_youtube_transcript(video_id, language)

            if not transcript_text:
                st.error("Transcript was empty or could not be read.")
                st.stop()

            st.success(f"Transcript loaded: {len(transcript_text)} characters")

            with st.expander("Preview transcript"):
                st.write(transcript_text[:4000])

            with st.spinner("Generating summary..."):
                summary = summarize_transcript(client, transcript_text)

            st.markdown("---")
            st.subheader("Bullet Point Summary")
            st.markdown(summary)

            st.download_button(
                label="Download Summary",
                data=summary,
                file_name=f"youtube_summary_{video_id}.txt",
                mime="text/plain",
            )

        except TranscriptsDisabled:
            st.error("Transcripts are disabled for this video.")
        except NoTranscriptFound:
            st.error("No transcript was found for this video in the selected language.")
        except Exception as exc:
            st.error(f"Could not load this video: {exc}")
    else:
        st.info("Enter a YouTube URL or video ID and click Summarize Video.")


if __name__ == "__main__":
    main()
