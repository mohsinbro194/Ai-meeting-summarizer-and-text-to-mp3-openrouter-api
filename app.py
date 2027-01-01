"""
OmniMeet AI Studio — Futuristic Meeting Summarizer & Neural Voice Studio.

Merged production Streamlit application powered by the OpenRouter Free API
(large-context LLMs + free audio understanding), with free neural Text-to-MP3
synthesis (Edge-TTS primary, gTTS fallback, optional OpenAI-compatible TTS)
and ffmpeg/pydub audio stitching.

Deployable on Streamlit Community Cloud with `requirements.txt` and `packages.txt`.
"""

from __future__ import annotations

import asyncio
import base64
import io
import json
import os
import re
import tempfile
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import edge_tts
import pandas as pd
import streamlit as st
from gtts import gTTS
from openai import OpenAI
from rag_store import RagKnowledgeBase
import shutil
import subprocess
try:
    import audioop  # noqa: F401
except ModuleNotFoundError:
    try:
        import audioop_lts as audioop  # type: ignore[no-redef]
        import sys
        sys.modules["audioop"] = audioop
    except ModuleNotFoundError:
        pass

# ---------------------------------------------------------------------------
# Page Configuration & Futuristic Cyber-Glass Theme
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="OmniMeet AI Studio",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

FUTURISTIC_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

:root {
    --bg-primary: #070b14;
    --bg-secondary: #0d1323;
    --card-bg: rgba(16, 24, 42, 0.72);
    --border-glow: rgba(56, 189, 248, 0.28);
    --accent-cyan: #38bdf8;
    --accent-purple: #a78bfa;
    --accent-emerald: #34d399;
    --text-main: #e2e8f0;
    --text-muted: #94a3b8;
}

html, body, [class*="css"] {
    font-family: 'Space Grotesk', sans-serif;
    color: var(--text-main);
}

.stApp {
    background:
        radial-gradient(circle at 12% 10%, rgba(56, 189, 248, 0.12), transparent 35%),
        radial-gradient(circle at 88% 15%, rgba(167, 139, 250, 0.12), transparent 38%),
        radial-gradient(circle at 50% 90%, rgba(52, 211, 153, 0.08), transparent 40%),
        linear-gradient(180deg, #05080f 0%, #091020 55%, #060a14 100%);
}

[data-testid="stSidebar"] {
    background: rgba(8, 13, 24, 0.92);
    border-right: 1px solid rgba(56, 189, 248, 0.18);
    backdrop-filter: blur(14px);
}

.hero-banner {
    background: linear-gradient(135deg, rgba(14, 23, 42, 0.88), rgba(24, 34, 62, 0.78));
    border: 1px solid rgba(56, 189, 248, 0.35);
    border-radius: 18px;
    padding: 1.4rem 1.8rem;
    margin-bottom: 1.2rem;
    box-shadow: 0 0 28px rgba(56, 189, 248, 0.12), inset 0 1px 0 rgba(255, 255, 255, 0.06);
}

.hero-title {
    font-size: 2rem;
    font-weight: 700;
    letter-spacing: -0.02em;
    background: linear-gradient(90deg, #38bdf8, #a78bfa, #34d399);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin: 0;
}

.hero-subtitle {
    color: var(--text-muted);
    font-size: 0.96rem;
    margin: 0.35rem 0 0 0;
}

.badge-row {
    display: flex;
    flex-wrap: wrap;
    gap: 0.45rem;
    margin-top: 0.75rem;
}

.cyber-badge {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.72rem;
    padding: 0.22rem 0.6rem;
    border-radius: 999px;
    border: 1px solid rgba(56, 189, 248, 0.35);
    background: rgba(56, 189, 248, 0.1);
    color: #bae6fd;
}

.glass-card {
    background: var(--card-bg);
    border: 1px solid var(--border-glow);
    border-radius: 14px;
    padding: 1rem 1.2rem;
    margin-bottom: 0.85rem;
    backdrop-filter: blur(12px);
    box-shadow: 0 8px 24px rgba(0, 0, 0, 0.25);
}

.metric-chip {
    background: rgba(15, 23, 42, 0.85);
    border: 1px solid rgba(167, 139, 250, 0.3);
    border-radius: 12px;
    padding: 0.7rem 0.9rem;
    text-align: center;
}

.metric-chip .label {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.72rem;
    color: #94a3b8;
    text-transform: uppercase;
}

.metric-chip .val {
    font-size: 1.3rem;
    font-weight: 700;
    color: #e2e8f0;
}

div.stButton > button, div.stDownloadButton > button {
    border-radius: 10px;
    border: 1px solid rgba(56, 189, 248, 0.45);
    background: linear-gradient(135deg, rgba(14, 165, 233, 0.22), rgba(139, 92, 246, 0.22));
    color: #f8fafc;
    font-weight: 600;
    transition: all 0.2s ease;
}

div.stButton > button:hover, div.stDownloadButton > button:hover {
    border-color: #38bdf8;
    box-shadow: 0 0 18px rgba(56, 189, 248, 0.35);
    transform: translateY(-1px);
}

.stTabs [data-baseweb="tab-list"] {
    gap: 0.5rem;
    background: rgba(15, 23, 42, 0.55);
    padding: 0.35rem;
    border-radius: 12px;
    border: 1px solid rgba(148, 163, 184, 0.16);
}

.stTabs [data-baseweb="tab"] {
    border-radius: 8px;
    color: #94a3b8;
    font-weight: 600;
}

.stTabs [aria-selected="true"] {
    background: linear-gradient(135deg, rgba(56, 189, 248, 0.22), rgba(167, 139, 250, 0.24)) !important;
    color: #f8fafc !important;
    border: 1px solid rgba(56, 189, 248, 0.4) !important;
}

code, pre {
    font-family: 'JetBrains Mono', monospace;
}
</style>
"""
st.markdown(FUTURISTIC_CSS, unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Constants & Model Defaults (OpenRouter Free Tier)
# ---------------------------------------------------------------------------
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"

FREE_LLM_MODELS: List[str] = [
    "z-ai/glm-5.3:free",
    "nvidia/nemotron-3-ultra-550b-a55b:free",
    "nvidia/nemotron-3.5-super-vl:free",
    "google/gemma-4-31b-it:free",
    "openrouter/free",
]

FREE_STT_MODELS: List[str] = [
    "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free",
    "openai/whisper-large-v3-turbo",
]

EDGE_VOICES: List[str] = [
    "en-US-AriaNeural",
    "en-US-GuyNeural",
    "en-US-JennyNeural",
    "en-GB-SoniaNeural",
    "en-GB-RyanNeural",
    "en-AU-NatashaNeural",
    "en-IN-NeerjaNeural",
    "ur-PK-UzmaNeural",
    "ur-PK-AsadNeural",
    "de-DE-KatjaNeural",
]

DEFAULT_CHUNK_CHARS_LLM = 18000
DEFAULT_CHUNK_CHARS_TTS = 2600


# ---------------------------------------------------------------------------
# Session State Initialization
# ---------------------------------------------------------------------------
def init_session_state() -> None:
    """Initialize required Streamlit session state keys."""
    defaults: Dict[str, Any] = {
        "transcript": "",
        "summary_data": None,
        "action_items_df": None,
        "generated_mp3_bytes": None,
        "generated_mp3_name": "omnimeet_voice.mp3",
        "last_source_name": "",
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def clear_workspace() -> None:
    """Reset all transcript, summary, and audio state values."""
    st.session_state.transcript = ""
    st.session_state.summary_data = None
    st.session_state.action_items_df = None
    st.session_state.generated_mp3_bytes = None
    st.session_state.generated_mp3_name = "omnimeet_voice.mp3"
    st.session_state.last_source_name = ""


# ---------------------------------------------------------------------------
# Secrets & OpenRouter Client
# ---------------------------------------------------------------------------
def get_openrouter_api_key() -> Optional[str]:
    """Read OPENROUTER_API_KEY from st.secrets with os.getenv fallback."""
    try:
        secret_key = st.secrets.get("OPENROUTER_API_KEY")
        if secret_key:
            return str(secret_key).strip()
    except Exception:
        pass
    env_key = os.getenv("OPENROUTER_API_KEY")
    return env_key.strip() if env_key else None


def get_openrouter_client(api_key: str) -> OpenAI:
    """Create an OpenAI-compatible client pointed at OpenRouter."""
    return OpenAI(
        base_url=OPENROUTER_BASE_URL,
        api_key=api_key,
        default_headers={
            "HTTP-Referer": "https://github.com/omnimeet-ai-studio",
            "X-Title": "OmniMeet AI Studio",
        },
    )


# ---------------------------------------------------------------------------
# Text & Subtitle Cleaning Utilities
# ---------------------------------------------------------------------------
def clean_subtitle_text(raw_text: str, filename: str = "") -> str:
    """Clean timestamps, cue numbers, HTML tags, and noise from .vtt/.srt files."""
    ext = os.path.splitext(filename.lower())[1]
    text = raw_text.replace("\r\n", "\n").replace("\r", "\n")

    if ext in {".vtt", ".srt"} or "-->" in text or text.lstrip().startswith("WEBVTT"):
        cleaned_lines: List[str] = []
        for line in text.split("\n"):
            stripped = line.strip()
            if not stripped:
                continue
            if stripped.upper().startswith(("WEBVTT", "NOTE", "STYLE", "REGION", "KIND:", "LANGUAGE:")):
                continue
            if re.match(r"^\d+$", stripped):
                continue
            if "-->" in stripped:
                continue
            # Remove VTT/SRT inline tags like <v Speaker>, <c>, <i>, 00:00:01.000
            stripped = re.sub(r"<[^>]+>", "", stripped)
            stripped = re.sub(r"\{\\[^}]+\}", "", stripped)
            stripped = re.sub(r"\s+", " ", stripped).strip()
            if stripped and (not cleaned_lines or cleaned_lines[-1] != stripped):
                cleaned_lines.append(stripped)
        return "\n".join(cleaned_lines)

    return text.strip()


def chunk_text_by_boundaries(text: str, max_chars: int) -> List[str]:
    """Split text into chunks respecting paragraph, newline, and sentence boundaries."""
    text = text.strip()
    if not text:
        return []
    if len(text) <= max_chars:
        return [text]

    segments = re.split(r"(?<=[.!?])\s+|\n+", text)
    chunks: List[str] = []
    current = ""

    for seg in segments:
        seg = seg.strip()
        if not seg:
            continue
        if len(seg) > max_chars:
            if current:
                chunks.append(current.strip())
                current = ""
            for i in range(0, len(seg), max_chars):
                chunks.append(seg[i : i + max_chars].strip())
        elif len(current) + len(seg) + 1 <= max_chars:
            current = f"{current} {seg}".strip() if current else seg
        else:
            chunks.append(current.strip())
            current = seg

    if current.strip():
        chunks.append(current.strip())
    return chunks


# ---------------------------------------------------------------------------
# Audio Transcription via OpenRouter
# ---------------------------------------------------------------------------
def transcribe_audio_openrouter(
    client: OpenAI,
    audio_bytes: bytes,
    filename: str,
    model_name: str,
) -> str:
    """
    Transcribe audio bytes using OpenRouter.

    Uses base64 `input_audio` chat completions for free multimodal Omni models
    (e.g., `nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free`), and falls back
    to `audio.transcriptions.create` for Whisper-style models.
    """
    ext = os.path.splitext(filename.lower())[1].lstrip(".")
    if ext == "m4a":
        audio_format = "mp4"
    elif ext in {"mp3", "wav", "webm", "ogg", "flac"}:
        audio_format = ext
    else:
        audio_format = "mp3"

    if "whisper" in model_name.lower() or "transcribe" in model_name.lower():
        buf = io.BytesIO(audio_bytes)
        buf.name = filename
        result = client.audio.transcriptions.create(model=model_name, file=buf)
        return getattr(result, "text", str(result)).strip()

    b64_audio = base64.b64encode(audio_bytes).decode("utf-8")
    response = client.chat.completions.create(
        model=model_name,
        temperature=0.0,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are an accurate speech-to-text transcriber. "
                    "Return only the verbatim transcript with natural punctuation. "
                    "Do not add summaries, intros, or commentary."
                ),
            },
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Transcribe this meeting audio accurately."},
                    {
                        "type": "input_audio",
                        "input_audio": {"data": b64_audio, "format": audio_format},
                    },
                ],
            },
        ],
    )
    content = response.choices[0].message.content
    return (content or "").strip()


# ---------------------------------------------------------------------------
# Structured LLM Summarization (with Chunking + Synthesis Pass)
# ---------------------------------------------------------------------------
SYSTEM_SUMMARY_PROMPT = """You are an elite executive meeting analyst.
Extract a structured summary strictly from the provided transcript.
CRITICAL GUARDRAILS:
- Never fabricate owners, names, or deadlines.
- If an owner is absent, use "Unassigned".
- If a due date is absent, use "Not specified".
- Return ONLY valid JSON matching this exact schema:
{
  "meeting_title": "string",
  "executive_summary": ["3-5 concise bullets"],
  "topics": [{"topic": "string", "summary": "string"}],
  "decisions": [{"decision": "string", "context": "string"}],
  "action_items": [
    {
      "task": "string",
      "owner": "string or Unassigned",
      "due_date": "string or Not specified",
      "priority": "High | Medium | Low",
      "source_quote": "short verbatim quote from transcript"
    }
  ],
  "open_questions": ["string"]
}
"""


def parse_json_safely(raw_text: str) -> Dict[str, Any]:
    """Extract and parse JSON from an LLM response with fallback cleaning."""
    text = raw_text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if not match:
            raise ValueError("Model response did not contain valid JSON.")
        data = json.loads(match.group(0))

    # Normalize missing keys safely
    normalized: Dict[str, Any] = {
        "meeting_title": str(data.get("meeting_title") or "Untitled Meeting"),
        "executive_summary": list(data.get("executive_summary") or []),
        "topics": list(data.get("topics") or []),
        "decisions": list(data.get("decisions") or []),
        "action_items": [],
        "open_questions": list(data.get("open_questions") or []),
    }
    for item in data.get("action_items") or []:
        if isinstance(item, dict):
            normalized["action_items"].append(
                {
                    "task": str(item.get("task") or "Unspecified task"),
                    "owner": str(item.get("owner") or "Unassigned"),
                    "due_date": str(item.get("due_date") or "Not specified"),
                    "priority": str(item.get("priority") or "Medium"),
                    "source_quote": str(item.get("source_quote") or ""),
                }
            )
    return normalized


def summarize_transcript(
    client: OpenAI,
    transcript: str,
    model_name: str,
    max_chunk_chars: int = DEFAULT_CHUNK_CHARS_LLM,
) -> Dict[str, Any]:
    """Summarize transcript using chunking + final synthesis pass when long."""
    chunks = chunk_text_by_boundaries(transcript, max_chunk_chars)
    if not chunks:
        raise ValueError("Transcript is empty.")

    if len(chunks) == 1:
        resp = client.chat.completions.create(
            model=model_name,
            temperature=0.2,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": SYSTEM_SUMMARY_PROMPT},
                {"role": "user", "content": f"Transcript:\n\n{chunks[0]}"},
            ],
        )
        return parse_json_safely(resp.choices[0].message.content or "")

    # Multi-chunk map step
    partial_summaries: List[str] = []
    progress = st.progress(0.0, text=f"Analyzing {len(chunks)} transcript chunks...")
    for idx, chunk in enumerate(chunks, start=1):
        resp = client.chat.completions.create(
            model=model_name,
            temperature=0.2,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "Extract key topics, decisions, action items (never invent owners or dates; "
                        "use Unassigned / Not specified), verbatim quotes, and open questions from this "
                        "meeting chunk as concise notes."
                    ),
                },
                {
                    "role": "user",
                    "content": f"Chunk {idx}/{len(chunks)}:\n\n{chunk}",
                },
            ],
        )
        partial_summaries.append(
            f"--- CHUNK {idx} ---\n{(resp.choices[0].message.content or '').strip()}"
        )
        progress.progress(idx / (len(chunks) + 1), text=f"Analyzed chunk {idx}/{len(chunks)}")

    # Final synthesis pass
    combined_notes = "\n\n".join(partial_summaries)
    final_resp = client.chat.completions.create(
        model=model_name,
        temperature=0.2,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": SYSTEM_SUMMARY_PROMPT},
            {
                "role": "user",
                "content": f"Synthesize these chunk notes into one cohesive JSON meeting summary:\n\n{combined_notes}",
            },
        ],
    )
    progress.progress(1.0, text="Synthesis complete!")
    return parse_json_safely(final_resp.choices[0].message.content or "")


def summary_to_markdown(summary: Dict[str, Any], action_df: Optional[pd.DataFrame]) -> str:
    """Export structured meeting summary into clean automation-ready Markdown."""
    lines: List[str] = [
        f"# {summary.get('meeting_title', 'Meeting Summary')}",
        "",
        "## Executive Summary",
    ]
    for bullet in summary.get("executive_summary", []):
        lines.append(f"- {bullet}")

    lines.extend(["", "## Key Topics"])
    for t in summary.get("topics", []):
        lines.append(f"- **{t.get('topic', 'Topic')}**: {t.get('summary', '')}")

    lines.extend(["", "## Decisions"])
    for d in summary.get("decisions", []):
        lines.append(f"- **{d.get('decision', 'Decision')}** — {d.get('context', '')}")

    lines.extend(["", "## Action Items"])
    rows = action_df.to_dict(orient="records") if action_df is not None else summary.get("action_items", [])
    if rows:
        lines.append("| Task | Owner | Due Date | Priority | Source Quote |")
        lines.append("| --- | --- | --- | --- | --- |")
        for r in rows:
            lines.append(
                f"| {r.get('task', '')} | {r.get('owner', 'Unassigned')} | "
                f"{r.get('due_date', 'Not specified')} | {r.get('priority', 'Medium')} | "
                f"{r.get('source_quote', '')} |"
            )
    else:
        lines.append("_No explicit action items captured._")

    lines.extend(["", "## Open Questions"])
    questions = summary.get("open_questions", [])
    if questions:
        for q in questions:
            lines.append(f"- {q}")
    else:
        lines.append("_None noted._")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Text-to-MP3 Voice Generation (Edge-TTS, gTTS fallback, pydub stitch)
# ---------------------------------------------------------------------------
async def _synthesize_edge_tts_to_file(text: str, voice: str, out_path: str) -> None:
    """Generate an MP3 file using free Microsoft Edge neural TTS."""
    communicate = edge_tts.Communicate(text=text, voice=voice)
    await communicate.save(out_path)


def generate_mp3_bytes(
    text: str,
    engine: str,
    voice: str,
    gtts_lang: str,
    chunk_chars: int = DEFAULT_CHUNK_CHARS_TTS,
) -> Tuple[bytes, int]:
    """
    Generate a single stitched MP3 byte payload from text chunks.

    Uses `ffmpeg` concat demuxer when available (Python 3.14-safe), with raw
    MP3 frame concatenation fallback if `ffmpeg` is not in PATH.
    Returns `(mp3_bytes, chunk_count)`.
    """
    chunks = chunk_text_by_boundaries(text, chunk_chars)
    if not chunks:
        raise ValueError("No text available for speech generation.")

    progress = st.progress(0.0, text=f"Synthesizing {len(chunks)} audio chunk(s)...")
    chunk_paths: List[str] = []

    with tempfile.TemporaryDirectory() as tmpdir:
        for idx, chunk in enumerate(chunks, start=1):
            chunk_path = os.path.join(tmpdir, f"chunk_{idx}.mp3")
            if engine == "Edge-TTS (Free Neural)":
                asyncio.run(_synthesize_edge_tts_to_file(chunk, voice, chunk_path))
            else:
                tts = gTTS(text=chunk, lang=gtts_lang)
                tts.save(chunk_path)
            chunk_paths.append(chunk_path)
            progress.progress(idx / len(chunks), text=f"Synthesized chunk {idx}/{len(chunks)}")

        final_path = os.path.join(tmpdir, "final_output.mp3")
        ffmpeg_bin = shutil.which("ffmpeg")
        if ffmpeg_bin and len(chunk_paths) > 1:
            list_path = os.path.join(tmpdir, "inputs.txt")
            with open(list_path, "w", encoding="utf-8") as lf:
                for p in chunk_paths:
                    safe_p = p.replace("'", "'\''")
                    lf.write(f"file '{safe_p}'\n")
            subprocess.run(
                [ffmpeg_bin, "-y", "-f", "concat", "-safe", "0", "-i", list_path, "-c:a", "libmp3lame", "-b:a", "128k", final_path],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            with open(final_path, "rb") as f:
                mp3_bytes = f.read()
        elif ffmpeg_bin and len(chunk_paths) == 1:
            with open(chunk_paths[0], "rb") as f:
                mp3_bytes = f.read()
        else:
            mp3_bytes = b"".join(open(p, "rb").read() for p in chunk_paths)

    return mp3_bytes, len(chunks)


def build_safe_filename(base_title: str, ext: str) -> str:
    """Generate a clean downloadable filename."""
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", base_title.strip()).strip("_").lower()
    if not slug:
        slug = "omnimeet"
    timestamp = datetime.now().strftime("%Y%m%d_%H%M")
    return f"{slug[:40]}_{timestamp}.{ext.lstrip('.')}"


# ---------------------------------------------------------------------------
# Sidebar Controls
# ---------------------------------------------------------------------------

def get_rag_kb() -> RagKnowledgeBase:
    """Return cached FAISS RAG knowledge base instance."""
    if "rag_kb" not in st.session_state:
        st.session_state.rag_kb = RagKnowledgeBase()
    return st.session_state.rag_kb


def build_tts_script(
    mode: str,
    transcript: str,
    summary: Optional[Dict[str, Any]],
    action_df: Optional[pd.DataFrame],
) -> str:
    """Build briefing text for Voice Studio based on selected mode."""
    if mode == "Executive Summary (Tab 2)" and summary:
        bullets = " ".join(summary.get("executive_summary", []))
        return f"{summary.get('meeting_title', 'Meeting Summary')}. Executive summary: {bullets}"
    if mode == "Action Items Only (Tab 2)" and action_df is not None and not action_df.empty:
        lines = ["Action items briefing."]
        for row in action_df.to_dict(orient="records"):
            lines.append(
                f"Task: {row.get('task', 'Unspecified')}. "
                f"Owner: {row.get('owner', 'Unassigned')}. "
                f"Due: {row.get('due_date', 'Not specified')}."
            )
        return " ".join(lines)
    return transcript


def answer_with_rag(
    client: OpenAI,
    kb: RagKnowledgeBase,
    question: str,
    llm_model: str,
    top_k: int = 5,
    doc_type_filter: str = "all",
    embedding_model: str = "",
) -> Tuple[str, List[Dict[str, Any]]]:
    """Retrieve FAISS chunks and generate a citation-grounded RAG answer."""
    hits = kb.search(
        query=question,
        top_k=top_k,
        doc_type_filter=doc_type_filter,
        client=client,
        embedding_model=embedding_model,
    )
    if not hits:
        return "No matching records were found in the FAISS knowledge base for that question.", []

    context_blocks = [
        f"[S{i} | {h.get('title')} | chunk {h.get('chunk_index')} | score {h.get('score')}]: {h.get('text')}"
        for i, h in enumerate(hits, start=1)
    ]
    context_str = "\n\n".join(context_blocks)

    resp = client.chat.completions.create(
        model=llm_model,
        temperature=0.15,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a grounded meeting & SOP RAG assistant. Answer strictly using the retrieved sources. "
                    "Cite sources inline as [S1], [S2], etc. If the retrieved context does not support an answer, "
                    "explicitly state what is missing instead of guessing."
                ),
            },
            {
                "role": "user",
                "content": f"Question: {question}\n\nRetrieved Sources:\n{context_str}",
            },
        ],
    )
    return (resp.choices[0].message.content or "").strip(), hits


def detect_decision_drift(
    client: OpenAI,
    kb: RagKnowledgeBase,
    summary: Dict[str, Any],
    llm_model: str,
    embedding_model: str = "",
) -> str:
    """Compare current decisions/actions against historical FAISS records."""
    queries = [d.get("decision", "") for d in summary.get("decisions", [])[:4]]
    queries += [a.get("task", "") for a in summary.get("action_items", [])[:4]]
    query_text = " | ".join(q for q in queries if q).strip()
    if not query_text:
        return "No decisions or action items available to compare against history."

    hits = kb.search(query=query_text, top_k=6, client=client, embedding_model=embedding_model)
    if not hits:
        return "No prior indexed meetings found yet; baseline established."

    prior_ctx = "\n".join(
        f"- [{h.get('title')} | c{h.get('chunk_index')}]: {h.get('text')}" for h in hits
    )
    current_json = json.dumps(
        {
            "meeting_title": summary.get("meeting_title"),
            "decisions": summary.get("decisions", []),
            "action_items": summary.get("action_items", []),
        },
        ensure_ascii=False,
    )
    resp = client.chat.completions.create(
        model=llm_model,
        temperature=0.1,
        messages=[
            {
                "role": "system",
                "content": (
                    "Compare the current meeting's decisions and action items against prior indexed records. "
                    "Flag any contradictions, shifted deadlines, reopened blockers, or repeat issues. "
                    "If none are found, state 'No drift detected.'"
                ),
            },
            {
                "role": "user",
                "content": f"Current Meeting:\n{current_json}\n\nPrior Knowledge Base Excerpts:\n{prior_ctx}",
            },
        ],
    )
    return (resp.choices[0].message.content or "").strip()


def render_sidebar() -> Dict[str, Any]:
    """Render sidebar configuration and return runtime settings."""
    with st.sidebar:
        st.markdown("## ⚡ OmniMeet Control")
        st.caption("OpenRouter Free API + Neural Voice Studio")

        api_key = get_openrouter_api_key()
        if api_key:
            st.success("OPENROUTER_API_KEY detected")
        else:
            st.error("OPENROUTER_API_KEY missing")
            st.caption("Add it to `.streamlit/secrets.toml` or environment variables.")

        st.markdown("### 🧠 LLM Summarizer")
        selected_llm = st.selectbox("Free OpenRouter Model", FREE_LLM_MODELS, index=0)
        custom_llm = st.text_input("Or custom OpenRouter model ID", value="")
        llm_model = custom_llm.strip() if custom_llm.strip() else selected_llm

        st.markdown("### 🔎 FAISS RAG Settings")
        embed_model = st.text_input("Embedding Model (optional API; blank = CPU hash)", value="", placeholder="e.g. openai/text-embedding-3-small")
        rag_top_k = st.slider("RAG Top-K Chunks", min_value=2, max_value=10, value=5)

        max_llm_chunk = st.slider(
            "LLM Chunk Size (chars)",
            min_value=6000,
            max_value=60000,
            value=DEFAULT_CHUNK_CHARS_LLM,
            step=2000,
        )

        st.markdown("### 🎙️ Speech-to-Text (Audio)")
        stt_model = st.selectbox("OpenRouter Audio Model", FREE_STT_MODELS, index=0)

        st.markdown("### 🔊 Voice Generator (TTS)")
        tts_engine = st.radio(
            "TTS Engine",
            ["Edge-TTS (Free Neural)", "gTTS (Free Fallback)"],
            index=0,
        )
        tts_voice = st.selectbox("Neural Voice (Edge-TTS)", EDGE_VOICES, index=0)
        gtts_lang = st.text_input("gTTS Language Code", value="en")
        max_tts_chunk = st.slider(
            "TTS Chunk Size (chars)",
            min_value=800,
            max_value=4500,
            value=DEFAULT_CHUNK_CHARS_TTS,
            step=200,
        )

        st.markdown("---")
        if st.button("🧹 Clear Workspace", use_container_width=True):
            clear_workspace()
            st.rerun()

    return {
        "api_key": api_key,
        "llm_model": llm_model,
        "stt_model": stt_model,
        "max_llm_chunk": max_llm_chunk,
        "embed_model": embed_model,
        "rag_top_k": rag_top_k,
        "tts_engine": tts_engine,
        "tts_voice": tts_voice,
        "gtts_lang": gtts_lang,
        "max_tts_chunk": max_tts_chunk,
    }


# ---------------------------------------------------------------------------
# Main Application UI
# ---------------------------------------------------------------------------
def main() -> None:
    """Run the OmniMeet AI Studio Streamlit app."""
    init_session_state()
    cfg = render_sidebar()

    st.markdown(
        """
        <div class="hero-banner">
            <h1 class="hero-title">⚡ OmniMeet AI Studio</h1>
            <p class="hero-subtitle">
                Unified Meeting Intelligence &amp; Neural Text-to-MP3 Voice Suite powered by
                <strong>OpenRouter Free Large-Context Models</strong> &amp; <strong>ffmpeg Audio Stitching</strong>.
            </p>
            <div class="badge-row">
                <span class="cyber-badge">OPENROUTER FREE API</span>
                <span class="cyber-badge">1M CONTEXT READY</span>
                <span class="cyber-badge">STRUCTURED JSON</span>
                <span class="cyber-badge">EDGE-TTS / GTTS</span>
                <span class="cyber-badge">FFMPEG MP3 STITCH</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tab_input, tab_summary, tab_voice, tab_rag = st.tabs(
        ["📥 1. Transcript & Audio Hub", "🧠 2. AI Meeting Summarizer", "🔊 3. Text-to-MP3 Voice Studio", "🔎 4. FAISS Knowledge Base (RAG)"]
    )

    # -----------------------------------------------------------------------
    # TAB 1: Transcript & Audio Hub
    # -----------------------------------------------------------------------
    with tab_input:
        col_upload, col_audio = st.columns(2, gap="large")

        with col_upload:
            st.markdown('<div class="glass-card"><strong>Upload Transcript</strong> (.txt, .md, .vtt, .srt)</div>', unsafe_allow_html=True)
            uploaded_text = st.file_uploader(
                "Drop transcript file",
                type=["txt", "md", "vtt", "srt"],
                key="transcript_uploader",
            )
            if uploaded_text is not None:
                raw_content = uploaded_text.read().decode("utf-8", errors="ignore")
                cleaned = clean_subtitle_text(raw_content, uploaded_text.name)
                if st.button("Load & Clean Transcript", use_container_width=True):
                    st.session_state.transcript = cleaned
                    st.session_state.last_source_name = uploaded_text.name
                    st.success(f"Loaded and cleaned `{uploaded_text.name}` ({len(cleaned):,} chars).")

        with col_audio:
            st.markdown('<div class="glass-card"><strong>Optional Audio Transcription</strong> (.mp3, .wav, .m4a, .webm)</div>', unsafe_allow_html=True)
            uploaded_audio = st.file_uploader(
                "Drop meeting audio file",
                type=["mp3", "wav", "m4a", "webm"],
                key="audio_uploader",
            )
            if uploaded_audio is not None:
                st.audio(uploaded_audio)
                if st.button("🎙️ Transcribe Audio with OpenRouter", use_container_width=True):
                    if not cfg["api_key"]:
                        st.error("OPENROUTER_API_KEY is required for audio transcription.")
                    else:
                        try:
                            client = get_openrouter_client(cfg["api_key"])
                            with st.spinner(f"Transcribing `{uploaded_audio.name}` via `{cfg['stt_model']}`..."):
                                text = transcribe_audio_openrouter(
                                    client=client,
                                    audio_bytes=uploaded_audio.getvalue(),
                                    filename=uploaded_audio.name,
                                    model_name=cfg["stt_model"],
                                )
                            st.session_state.transcript = text
                            st.session_state.last_source_name = uploaded_audio.name
                            st.success(f"Transcription complete ({len(text):,} characters).")
                        except Exception as exc:
                            st.error(f"Audio transcription failed: {exc}")

        st.markdown("### 📝 Active Workspace Transcript")
        st.session_state.transcript = st.text_area(
            "Paste or edit your active transcript (shared across Summarizer & Voice Studio)",
            value=st.session_state.transcript,
            height=280,
            placeholder="Paste meeting notes, cleaned subtitles, or transcribed audio here...",
        )

        char_count = len(st.session_state.transcript)
        llm_chunks = len(chunk_text_by_boundaries(st.session_state.transcript, cfg["max_llm_chunk"]))
        tts_chunks = len(chunk_text_by_boundaries(st.session_state.transcript, cfg["max_tts_chunk"]))

        m1, m2, m3 = st.columns(3)
        with m1:
            st.markdown(f'<div class="metric-chip"><div class="label">Characters</div><div class="val">{char_count:,}</div></div>', unsafe_allow_html=True)
        with m2:
            st.markdown(f'<div class="metric-chip"><div class="label">Est. LLM Chunks</div><div class="val">{llm_chunks}</div></div>', unsafe_allow_html=True)
        with m3:
            st.markdown(f'<div class="metric-chip"><div class="label">Est. MP3 Chunks</div><div class="val">{tts_chunks}</div></div>', unsafe_allow_html=True)

    # -----------------------------------------------------------------------
    # TAB 2: AI Meeting Summarizer
    # -----------------------------------------------------------------------
    with tab_summary:
        st.markdown("### 🧠 Structured Meeting Intelligence")
        if st.button("⚡ Generate Structured Summary", use_container_width=True):
            if not cfg["api_key"]:
                st.error("OPENROUTER_API_KEY is missing. Configure it in secrets or environment.")
            elif not st.session_state.transcript.strip():
                st.warning("Please upload, transcribe, or paste a transcript in Tab 1 first.")
            else:
                try:
                    client = get_openrouter_client(cfg["api_key"])
                    with st.spinner(f"Running OpenRouter `{cfg['llm_model']}` (temperature=0.2)..."):
                        result = summarize_transcript(
                            client=client,
                            transcript=st.session_state.transcript,
                            model_name=cfg["llm_model"],
                            max_chunk_chars=cfg["max_llm_chunk"],
                        )
                    st.session_state.summary_data = result
                    st.session_state.action_items_df = pd.DataFrame(result.get("action_items", []))
                    st.success("Meeting summary generated successfully.")
                except Exception as exc:
                    st.error(f"Summarization failed: {exc}")

        summary = st.session_state.summary_data
        if summary:
            st.markdown(f'<div class="glass-card"><h3 style="margin:0;">{summary.get("meeting_title", "Untitled Meeting")}</h3></div>', unsafe_allow_html=True)

            col_exec, col_dec = st.columns(2, gap="large")
            with col_exec:
                st.markdown("#### Executive Summary")
                for b in summary.get("executive_summary", []):
                    st.markdown(f"- {b}")

            with col_dec:
                st.markdown("#### Decisions")
                decisions = summary.get("decisions", [])
                if decisions:
                    for d in decisions:
                        st.markdown(f"- **{d.get('decision', '')}** — {d.get('context', '')}")
                else:
                    st.caption("No explicit decisions detected.")

            st.markdown("#### Key Topics")
            for t in summary.get("topics", []):
                with st.expander(t.get("topic", "Topic"), expanded=False):
                    st.write(t.get("summary", ""))

            st.markdown("#### Editable Action Items")
            if st.session_state.action_items_df is not None and not st.session_state.action_items_df.empty:
                st.session_state.action_items_df = st.data_editor(
                    st.session_state.action_items_df,
                    use_container_width=True,
                    num_rows="dynamic",
                    key="action_items_editor",
                )
            else:
                st.info("No explicit action items extracted.")

            st.markdown("#### Open Questions")
            for q in summary.get("open_questions", []):
                st.markdown(f"- {q}")

            # Sync edited action items into JSON export
            export_payload = dict(summary)
            if st.session_state.action_items_df is not None:
                export_payload["action_items"] = st.session_state.action_items_df.to_dict(orient="records")

            md_text = summary_to_markdown(export_payload, st.session_state.action_items_df)
            json_text = json.dumps(export_payload, indent=2, ensure_ascii=False)
            title_base = export_payload.get("meeting_title", "meeting_summary")

            rag_col1, rag_col2 = st.columns(2)
            with rag_col1:
                if st.button("📌 Index Summary & Transcript into FAISS", use_container_width=True):
                    kb = get_rag_kb()
                    client = get_openrouter_client(cfg["api_key"]) if cfg["api_key"] else None
                    res_t = kb.ingest_document(summary.get("meeting_title", "Meeting"), st.session_state.transcript, "transcript", ["meeting", "transcript"], client, cfg["embed_model"])
                    res_s = kb.ingest_document(f"{summary.get('meeting_title', 'Meeting')} (Summary)", md_text, "summary", ["meeting", "summary"], client, cfg["embed_model"])
                    st.success(f"Indexed {res_t['chunks_added']} transcript + {res_s['chunks_added']} summary chunks ({res_t['embed_mode']}).")
            with rag_col2:
                if st.button("⚠️ Check Decision & Action Drift", use_container_width=True):
                    if not cfg["api_key"]:
                        st.error("OPENROUTER_API_KEY is required for drift analysis.")
                    else:
                        kb = get_rag_kb()
                        client = get_openrouter_client(cfg["api_key"])
                        with st.spinner("Comparing against FAISS history..."):
                            st.session_state["last_drift_report"] = detect_decision_drift(client, kb, export_payload, cfg["llm_model"], cfg["embed_model"])
            if st.session_state.get("last_drift_report"):
                st.markdown("#### Historical Drift Check")
                st.info(st.session_state["last_drift_report"])

            dl1, dl2 = st.columns(2)
            with dl1:
                st.download_button(
                    "⬇️ Download Markdown (.md)",
                    data=md_text.encode("utf-8"),
                    file_name=build_safe_filename(title_base, "md"),
                    mime="text/markdown",
                    use_container_width=True,
                )
            with dl2:
                st.download_button(
                    "⬇️ Download JSON (.json)",
                    data=json_text.encode("utf-8"),
                    file_name=build_safe_filename(title_base, "json"),
                    mime="application/json",
                    use_container_width=True,
                )

    # -----------------------------------------------------------------------
    # TAB 3: Text-to-MP3 Voice Studio
    # -----------------------------------------------------------------------
    with tab_voice:
        st.markdown("### 🔊 Neural Text-to-MP3 Voice Studio")
        tts_source = st.radio(
            "What would you like to convert to MP3?",
            ["Active Transcript", "Executive Summary (Tab 2)", "Action Items Only (Tab 2)"],
            horizontal=True,
        )
        text_for_tts = build_tts_script(tts_source, st.session_state.transcript, st.session_state.summary_data, st.session_state.action_items_df)

        est_chunks = len(chunk_text_by_boundaries(text_for_tts, cfg["max_tts_chunk"]))
        c1, c2 = st.columns(2)
        with c1:
            st.markdown(f'<div class="metric-chip"><div class="label">Source Characters</div><div class="val">{len(text_for_tts):,}</div></div>', unsafe_allow_html=True)
        with c2:
            st.markdown(f'<div class="metric-chip"><div class="label">Estimated Audio Chunks</div><div class="val">{est_chunks}</div></div>', unsafe_allow_html=True)

        if st.button("🎵 Synthesize Downloadable MP3", use_container_width=True):
            if not text_for_tts.strip():
                st.warning("No text available to synthesize. Add content in Tab 1 first.")
            else:
                try:
                    with st.spinner(f"Generating MP3 with {cfg['tts_engine']}..."):
                        mp3_bytes, count = generate_mp3_bytes(
                            text=text_for_tts,
                            engine=cfg["tts_engine"],
                            voice=cfg["tts_voice"],
                            gtts_lang=cfg["gtts_lang"],
                            chunk_chars=cfg["max_tts_chunk"],
                        )
                    st.session_state.generated_mp3_bytes = mp3_bytes
                    base_name = (
                        st.session_state.summary_data.get("meeting_title", "omnimeet_voice")
                        if st.session_state.summary_data
                        else (st.session_state.last_source_name or "omnimeet_voice")
                    )
                    st.session_state.generated_mp3_name = build_safe_filename(base_name, "mp3")
                    st.success(f"Stitched {count} chunk(s) into a single MP3 ({len(mp3_bytes) / 1024:.1f} KB).")
                except Exception as exc:
                    st.error(f"MP3 generation failed: {exc}")

        if st.session_state.generated_mp3_bytes:
            st.markdown("#### Live Preview")
            st.audio(st.session_state.generated_mp3_bytes, format="audio/mp3")
            st.download_button(
                "⬇️ Download MP3 (.mp3)",
                data=st.session_state.generated_mp3_bytes,
                file_name=st.session_state.generated_mp3_name,
                mime="audio/mpeg",
                use_container_width=True,
            )



    # -----------------------------------------------------------------------
    # TAB 4: FAISS Knowledge Base (RAG)
    # -----------------------------------------------------------------------
    with tab_rag:
        kb = get_rag_kb()
        st.markdown("### 🔎 Persistent FAISS Knowledge Base & Grounded Q&A")

        rag_m1, rag_m2, rag_m3 = st.columns(3)
        with rag_m1:
            st.markdown(f'<div class="metric-chip"><div class="label">Indexed Chunks</div><div class="val">{len(kb.records)}</div></div>', unsafe_allow_html=True)
        with rag_m2:
            st.markdown(f'<div class="metric-chip"><div class="label">FAISS Vectors</div><div class="val">{kb.index.ntotal}</div></div>', unsafe_allow_html=True)
        with rag_m3:
            st.markdown(f'<div class="metric-chip"><div class="label">Documents</div><div class="val">{len(kb.list_documents())}</div></div>', unsafe_allow_html=True)

        ingest_col, backup_col = st.columns([2, 1], gap="large")
        with ingest_col:
            st.markdown("#### Ingest Reference SOPs, Notes, or Active Transcript")
            sop_title = st.text_input("Document Title", value=st.session_state.last_source_name or "Meeting / SOP Record")
            sop_type = st.selectbox("Record Type", ["transcript", "summary", "sop"], index=2)
            sop_tags = st.text_input("Tags (comma-separated)", value="operations, review")
            sop_files = st.file_uploader("Upload additional reference files (.txt, .md, .vtt, .srt)", type=["txt", "md", "vtt", "srt"], accept_multiple_files=True, key="rag_sop_uploader")
            if st.button("➕ Index Active Transcript into FAISS", use_container_width=True):
                if not st.session_state.transcript.strip():
                    st.warning("Active transcript is empty.")
                else:
                    client = get_openrouter_client(cfg["api_key"]) if cfg["api_key"] else None
                    info = kb.ingest_document(sop_title, st.session_state.transcript, sop_type, sop_tags.split(","), client, cfg["embed_model"])
                    st.success(f"Added {info['chunks_added']} chunks ({info['embed_mode']}).")
            if sop_files:
                for f in sop_files:
                    txt = clean_subtitle_text(f.read().decode("utf-8", errors="ignore"), f.name)
                    client = get_openrouter_client(cfg["api_key"]) if cfg["api_key"] else None
                    info = kb.ingest_document(f.name, txt, "sop", sop_tags.split(","), client, cfg["embed_model"])
                    st.caption(f"Indexed `{f.name}` ({info['chunks_added']} chunks)")

        with backup_col:
            st.markdown("#### Backup & Restore")
            st.download_button("⬇️ Export FAISS KB (.zip)", data=kb.export_zip_bytes(), file_name="omnimeet_faiss_kb.zip", mime="application/zip", use_container_width=True)
            restore_zip = st.file_uploader("Restore KB ZIP", type=["zip"], key="rag_zip_restore")
            if restore_zip is not None and st.button("♻️ Restore Archive", use_container_width=True):
                count = kb.import_zip_bytes(restore_zip.getvalue())
                st.success(f"Restored {count} chunks.")
                st.rerun()
            if st.button("🗑️ Reset FAISS Index", use_container_width=True):
                kb.clear()
                st.success("FAISS knowledge base cleared.")
                st.rerun()

        docs = kb.list_documents()
        if docs:
            st.markdown("#### Indexed Sources")
            st.dataframe(pd.DataFrame(docs), use_container_width=True, hide_index=True)

        st.markdown("#### Ask Across All Meetings & SOPs (Cited RAG)")
        q_col, f_col = st.columns([3, 1])
        with q_col:
            rag_question = st.text_input("Question", placeholder="e.g., What blockers were mentioned last week, or who owns the follow-up?")
        with f_col:
            rag_filter = st.selectbox("Filter Type", ["all", "transcript", "summary", "sop"], index=0)

        if st.button("🔍 Retrieve & Answer", use_container_width=True):
            if not cfg["api_key"]:
                st.error("OPENROUTER_API_KEY is required for grounded RAG answers.")
            elif not rag_question.strip():
                st.warning("Enter a question first.")
            else:
                try:
                    client = get_openrouter_client(cfg["api_key"])
                    with st.spinner("Searching FAISS & synthesizing cited answer..."):
                        answer, hits = answer_with_rag(client, kb, rag_question, cfg["llm_model"], cfg["rag_top_k"], rag_filter, cfg["embed_model"])
                    st.markdown('<div class="glass-card">' + answer.replace("\n", "<br>") + "</div>", unsafe_allow_html=True)
                    with st.expander(f"Retrieved FAISS Sources ({len(hits)})", expanded=True):
                        for i, h in enumerate(hits, start=1):
                            st.markdown(f"**[S{i}] {h.get('title')}** (`{h.get('doc_type')}`, chunk `{h.get('chunk_index')}`, score `{h.get('score')}`)")
                            st.caption(h.get("text", ""))
                except Exception as exc:
                    st.error(f"RAG query failed: {exc}")


if __name__ == "__main__":
    main()
