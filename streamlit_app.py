import os
import requests
import openai
import streamlit as st
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# Configuration
def get_config():
    """Load API keys from environment variables or Streamlit secrets."""
    searchapi_key = os.getenv("SEARCHAPI_API_KEY")
    openai_key = os.getenv("OPENAI_API_KEY")
    if hasattr(st, "secrets"):
        searchapi_key = searchapi_key or st.secrets.get("SEARCHAPI_API_KEY")
        openai_key = openai_key or st.secrets.get("OPENAI_API_KEY")
    return searchapi_key, openai_key

SEARCHAPI_API_KEY, OPENAI_API_KEY = get_config()
openai.api_key = OPENAI_API_KEY


def get_youtube_transcript(video_id):
    """Fetch transcript from SearchAPI.io"""
    if not SEARCHAPI_API_KEY:
        st.error("SEARCHAPI_API_KEY is not configured. Add it to your deployment environment or .env file.")
        return None

    url = "https://www.searchapi.io/api/v1/search"
    params = {
        "engine": "youtube_transcripts",
        "video_id": video_id,
        "api_key": SEARCHAPI_API_KEY
    }
    
    try:
        response = requests.get(url, params=params)
        response.raise_for_status()
        data = response.json()
        
        if "transcripts" in data and data["transcripts"]:
            return data["transcripts"]
        else:
            st.error("No transcripts found for this video.")
            return None
            
    except requests.exceptions.RequestException as e:
        st.error(f"Error fetching transcript: {e}")
        return None


def combine_transcript(transcripts):
    """Combine transcript segments into a single text"""
    full_text = ""
    for segment in transcripts:
        full_text += segment["text"] + " "
    return full_text.strip()


def summarize_transcript(transcript_text):
    """Use GPT-4o to create bullet point summary"""
    prompt = f"""You are an expert at summarizing video content. Please provide a comprehensive bullet point summary of the following video transcript. Include the main points, key takeaways, and important details. Format your response as clear, concise bullet points.

Video Transcript:
{transcript_text}

Bullet Point Summary:"""
    
    try:
        completion = openai.ChatCompletion.create(
            model="gpt-4o",
            messages=[
                {"role": "user", "content": prompt}
            ]
        )
        return completion.choices[0].message.content
    except openai.error.OpenAIError as e:
        st.error(f"Error calling OpenAI API: {e}")
        return None


def validate_video_id(video_id):
    """Validate YouTube video ID format (11 characters)"""
    if len(video_id) != 11:
        return False
    # YouTube video IDs can contain letters, numbers, - and _
    import re
    return bool(re.match(r'^[A-Za-z0-9_-]{11}$', video_id))


def main():
    # Page configuration
    st.set_page_config(
        page_title="YouTube Video Summarizer",
        page_icon="🎬",
        layout="centered"
    )
    
    # Title and subheader
    st.title("🎬 YouTube Video Summarizer")
    st.subheader("Get AI-powered bullet point summaries of any YouTube video")
    
    # Sidebar with instructions
    with st.sidebar:
        st.header("How to use")
        st.markdown("""
        1. Find a YouTube video you want to summarize
        2. Copy the video ID from the URL:
           - From `youtube.com/watch?v=VIDEO_ID`
           - Or from `youtu.be/VIDEO_ID`
        3. Paste the video ID below
        4. Click **Summarize Video**
        
        **Note:** Video ID must be exactly 11 characters.
        """)
    
    # Input section
    video_id = st.text_input(
        "Enter YouTube Video ID",
        placeholder="e.g., dQw4w9WgXcQ",
        help="The video ID is the 11-character code at the end of a YouTube URL"
    )

    if not SEARCHAPI_API_KEY:
        st.warning("Missing SearchAPI.io API key. Set SEARCHAPI_API_KEY in your deployment environment.")
    if not OPENAI_API_KEY:
        st.warning("Missing OpenAI API key. Set OPENAI_API_KEY in your deployment environment.")
    
    # Button to trigger summarization
    if st.button("Summarize Video", type="primary"):
        # Validate input
        if not video_id:
            st.warning("Please enter a YouTube video ID.")
        elif not validate_video_id(video_id):
            st.error(f"Invalid video ID format. YouTube video IDs must be exactly 11 characters. Your input has {len(video_id)} characters.")
        else:
            # Step 1: Fetch transcript
            with st.spinner("📡 Fetching transcript from YouTube..."):
                transcripts = get_youtube_transcript(video_id)
            
            if transcripts:
                st.success(f"✅ Successfully fetched {len(transcripts)} transcript segments!")
                
                # Step 2: Combine transcript
                with st.spinner("📝 Combining transcript segments..."):
                    full_transcript = combine_transcript(transcripts)
                st.info(f"📄 Combined transcript: {len(full_transcript)} characters")
                
                # Step 3: Summarize with GPT-4o
                with st.spinner("🤖 Generating summary with GPT-4o..."):
                    summary = summarize_transcript(full_transcript)
                
                if summary:
                    st.success("✅ Summary generated successfully!")
                    
                    # Display the summary
                    st.markdown("---")
                    st.markdown("### 📋 Bullet Point Summary:")
                    st.markdown(summary)
                    
                    # Option to copy summary
                    st.download_button(
                        label="📥 Download Summary",
                        data=summary,
                        file_name=f"youtube_summary_{video_id}.txt",
                        mime="text/plain"
                    )
    else:
        st.info("👆 Enter a YouTube video ID and click 'Summarize Video' to get started.")


if __name__ == "__main__":
    main()