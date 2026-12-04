import os
import re
import uuid

import streamlit as st
from dotenv import load_dotenv

load_dotenv()

from core.rag_engine import ask_question
from main import format_report_markdown, run_pipeline
from utils.audio_processor import DOWNLOAD_DIR

st.set_page_config(
    page_title="AI Video Assistant",
    page_icon=":material/movie:",
    layout="wide",
    initial_sidebar_state="expanded",
)

PIPELINE_STEPS = [
    ("audio", ":material/graphic_eq:", "Audio processing"),
    ("transcript", ":material/subtitles:", "Transcription"),
    ("title", ":material/label:", "Title generation"),
    ("summary", ":material/summarize:", "Summarisation"),
    ("extract", ":material/fact_check:", "Action & decision extraction"),
    ("rag", ":material/psychology:", "RAG index"),
]

STARTER_PROMPTS = {
    ":material/summarize: Key takeaways": "What are the main takeaways from this video?",
    ":material/checklist: Action items": "What action items and deadlines were mentioned?",
    ":material/gavel: Decisions": "What key decisions were made?",
}


def init_session_state() -> None:
    st.session_state.setdefault("result", None)
    st.session_state.setdefault("chat_history", [])
    st.session_state.setdefault("pipeline_steps", {})


def save_uploaded_media(uploaded_file) -> str:
    os.makedirs(DOWNLOAD_DIR, exist_ok=True)
    safe_name = os.path.basename(uploaded_file.name)
    target_path = os.path.join(DOWNLOAD_DIR, f"upload_{uuid.uuid4().hex[:8]}_{safe_name}")
    with open(target_path, "wb") as f:
        f.write(uploaded_file.getbuffer())
    return target_path


def safe_filename(title: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", title.strip()).strip("_").lower()
    return f"{slug or 'video_report'}.md"


def render_sidebar_status(container) -> None:
    steps = st.session_state.pipeline_steps
    if not steps:
        return
    with container:
        st.divider()
        st.caption("Pipeline status")
        for key, icon, label in PIPELINE_STEPS:
            state = steps.get(key, "pending")
            if state == "done":
                st.markdown(f":green[:material/check_circle:] {label}")
            elif state == "active":
                st.markdown(f":violet[:material/autorenew:] **{label}**")
            elif state == "error":
                st.markdown(f":red[:material/error:] {label}")
            else:
                st.markdown(f":gray[{icon}] {label}")


init_session_state()

# ─── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("AI Video Assistant")
    st.caption("Transcribe, summarise, and chat with your videos or meetings.")
    st.divider()

    source_mode = st.segmented_control(
        "Input type",
        ["YouTube URL", "Upload file", "Local path"],
        default="YouTube URL",
        required=True,
        key="source_mode",
        width="stretch",
    )

    source_value = ""
    uploaded_media = None
    if source_mode == "YouTube URL":
        source_value = st.text_input(
            "YouTube URL",
            placeholder="https://www.youtube.com/watch?v=...",
            key="youtube_url",
        )
    elif source_mode == "Upload file":
        uploaded_media = st.file_uploader(
            "Video or audio file",
            type=["mp4", "mkv", "mov", "webm", "mp3", "wav", "m4a"],
            key="uploaded_media",
        )
    else:
        source_value = st.text_input(
            "Local file path",
            placeholder=r"D:\path\to\meeting.mp4",
            key="local_path",
        )

    language = st.segmented_control(
        "Language",
        ["english", "hinglish"],
        default="english",
        required=True,
        format_func=str.capitalize,
        key="language",
        width="stretch",
    )

    run_btn = st.button(
        "Analyse",
        type="primary",
        icon=":material/bolt:",
        width="stretch",
        key="analyse_btn",
    )

    sidebar_status_slot = st.empty()
    if st.session_state.pipeline_steps:
        render_sidebar_status(sidebar_status_slot.container())

# ─── Main Header ────────────────────────────────────────────────────────────────
st.title("AI Video Assistant")
st.caption("Transcribe · Summarise · Extract insights · Chat with your meetings")

# ─── Run Pipeline ───────────────────────────────────────────────────────────────
if run_btn:
    resolved_source = ""
    if source_mode == "Upload file":
        if uploaded_media is None:
            st.error("Please upload a video or audio file before analysing.")
        else:
            resolved_source = save_uploaded_media(uploaded_media)
    else:
        resolved_source = (source_value or "").strip()
        if not resolved_source:
            st.error("Please enter a YouTube URL or local file path.")

    if resolved_source:
        st.session_state.result = None
        st.session_state.chat_history = []
        st.session_state.pipeline_steps = {key: "pending" for key, _, _ in PIPELINE_STEPS}

        step_labels = {key: label for key, _, label in PIPELINE_STEPS}

        with st.status("Analysing media...", expanded=True) as status_box:
            def on_step(step_key: str, state: str) -> None:
                st.session_state.pipeline_steps[step_key] = state
                if state == "active":
                    status_box.update(label=f"{step_labels[step_key]}...", state="running")
                elif state == "done":
                    status_box.write(f":green[:material/check_circle:] {step_labels[step_key]}")
                render_sidebar_status(sidebar_status_slot.container())

            try:
                result = run_pipeline(
                    resolved_source,
                    language=language or "english",
                    on_step=on_step,
                )
                st.session_state.result = result
                status_box.update(label="Analysis complete", state="complete", expanded=False)
            except Exception as exc:
                for key, state in st.session_state.pipeline_steps.items():
                    if state == "active":
                        st.session_state.pipeline_steps[key] = "error"
                render_sidebar_status(sidebar_status_slot.container())
                status_box.update(label="Analysis failed", state="error", expanded=True)
                st.error(f"Analysis failed: {exc}")

# ─── Results View ───────────────────────────────────────────────────────────────
if st.session_state.result:
    result = st.session_state.result

    with st.container(border=True):
        header_col, export_col = st.columns([4, 1], vertical_alignment="center")
        with header_col:
            st.caption("Session title")
            st.subheader(result["title"])
        with export_col:
            st.download_button(
                "Export report",
                data=format_report_markdown(result),
                file_name=safe_filename(result["title"]),
                mime="text/markdown",
                icon=":material/download:",
                width="stretch",
                key="download_report_btn",
            )

    summary_col, transcript_col = st.columns([3, 2], gap="medium")
    with summary_col:
        with st.container(border=True, height="stretch"):
            st.markdown("#### :material/summarize: Summary")
            st.markdown(result["summary"])

    with transcript_col:
        with st.container(border=True, height="stretch"):
            st.markdown("#### :material/subtitles: Transcript")
            with st.container(height=280, border=False):
                st.text(result["transcript"])

    action_col, decision_col, question_col = st.columns(3, gap="medium")
    with action_col:
        with st.container(border=True, height="stretch"):
            st.markdown("#### :material/checklist: Action items")
            st.markdown(result["action_items"])

    with decision_col:
        with st.container(border=True, height="stretch"):
            st.markdown("#### :material/gavel: Key decisions")
            st.markdown(result["key_decisions"])

    with question_col:
        with st.container(border=True, height="stretch"):
            st.markdown("#### :material/help: Open questions")
            st.markdown(result["open_questions"])

    st.divider()

    # ─── RAG Chat ───────────────────────────────────────────────────────────────
    chat_header_col, clear_col = st.columns([5, 1], vertical_alignment="center")
    with chat_header_col:
        st.subheader("Chat with your meeting", anchor=False)
    with clear_col:
        if st.session_state.chat_history:
            if st.button(
                "Clear chat",
                type="secondary",
                icon=":material/delete:",
                width="stretch",
                key="clear_chat_btn",
            ):
                st.session_state.chat_history = []
                st.rerun()

    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    prompt = st.chat_input(
        "Ask anything about your meeting transcript...",
        submit_mode="disable",
        key="rag_chat_input",
    )

    if not st.session_state.chat_history:
        suggestions_slot = st.empty()
        picked = suggestions_slot.pills(
            "Suggested questions",
            list(STARTER_PROMPTS.keys()),
            label_visibility="collapsed",
            key="starter_pills",
        )
        if picked:
            prompt = STARTER_PROMPTS[picked]
        if prompt:
            suggestions_slot.empty()

    if prompt and prompt.strip():
        clean_prompt = prompt.strip()
        st.session_state.chat_history.append(
            {"id": uuid.uuid4().hex, "role": "user", "content": clean_prompt}
        )
        with st.chat_message("user"):
            st.markdown(clean_prompt)

        with st.chat_message("assistant"):
            with st.spinner("Searching transcript..."):
                try:
                    answer = ask_question(result["rag_chain"], clean_prompt)
                except Exception as exc:
                    answer = f"Failed to answer question: {exc}"
            st.markdown(answer)

        st.session_state.chat_history.append(
            {"id": uuid.uuid4().hex, "role": "assistant", "content": answer}
        )
        st.rerun()

else:
    with st.container(border=True):
        st.markdown("#### :material/movie: Ready to analyse")
        st.write(
            "Choose a YouTube URL, upload a media file, or enter a local file path in the sidebar, "
            "select the language, and click **Analyse** to generate a transcript, summary, extracted "
            "insights, and a Q&A chat."
        )
        with st.container(horizontal=True):
            st.badge("Transcription", icon=":material/subtitles:", color="violet")
            st.badge("Summarisation", icon=":material/summarize:", color="blue")
            st.badge("Action & decisions", icon=":material/fact_check:", color="orange")
            st.badge("RAG chat", icon=":material/psychology:", color="green")
