# AI Video Assistant

Turn long YouTube videos, recorded meetings, and lectures into structured notes, actionable takeaways, and an interactive Q&A assistant—supporting both **English** and **Hinglish** audio.

**Live App:** [AI Video Assistant on Streamlit Community Cloud](https://harsh-raj-jordan-ai-video-assistant-app-dtprji.streamlit.app/)

---

## Problem Statement

Recorded meetings, tutorials, and talks often run anywhere from 15 minutes to several hours. Finding specific details later requires scrubbing through timelines or rewatching large portions of video. Standard transcript dumps are hard to scan, lack structure, and do not answer follow-up questions. Additionally, many Indian workplace and educational videos mix Hindi and English (**Hinglish**), where English-only speech-to-text models struggle.

**AI Video Assistant** solves this end-to-end by automating:
1. Audio extraction and preprocessing from YouTube links or local/uploaded media files.
2. Accurate transcription with automatic routing between **OpenAI Whisper** (English) and **Sarvam AI** (Hinglish → English).
3. Map-reduce summarization and concise title generation.
4. Extraction of **Action Items** (with owners & deadlines), **Key Decisions**, and **Open Questions**.
5. Semantic indexing in **ChromaDB** so you can chat with the transcript via **Retrieval-Augmented Generation (RAG)** and export a full Markdown report.

---

## Tech Stack & Role of Each Component

| Layer | Technology | Purpose in This Project |
| :--- | :--- | :--- |
| **Media Acquisition** | `yt-dlp` (+ Node.js EJS runtime) | Downloads the best audio stream from YouTube URLs (`utils/audio_processor.py`). |
| **Audio Processing** | `FFmpeg`, `pydub` | Converts audio/video to **16 kHz mono WAV** and splits long recordings into **10-minute chunks** (`utils/audio_processor.py`). |
| **Speech-to-Text (English)** | `openai-whisper`, `PyTorch` | Runs local Whisper transcription on CPU/GPU (`core/transcriber.py`). |
| **Speech-to-Text (Hinglish)** | `Sarvam AI` (`saaras:v2.5`), `requests` | Splits chunks into **25-second pieces** and calls Sarvam's speech-to-text-translate API to produce an English transcript (`core/transcriber.py`). |
| **LLM Inference** | `Groq` (`langchain-groq`, default `openai/gpt-oss-20b`) | Powers title generation, summarization, structured extraction, and RAG answers (`core/llm.py`). |
| **LLM Orchestration** | `LangChain` (`langchain-core`, `langchain-text-splitters`, `langchain-community`) | Builds LCEL chains and splits long transcripts into manageable chunks. |
| **Embeddings & Vector DB** | `sentence-transformers` (`all-MiniLM-L6-v2`), `langchain-huggingface`, `ChromaDB` | Embeds 500-character transcript chunks and persists them in `vector_db/` for top-`k` semantic search (`core/vector_store.py`). |
| **Web Interface** | `Streamlit` (`>=1.68.0`) | Dark-themed UI with live pipeline status, file upload, starter prompt pills, RAG chat, and Markdown export (`app.py`, `.streamlit/config.toml`). |
| **Config & Packaging** | `python-dotenv`, `Docker` | Loads API keys/model settings from `.env` and packages `ffmpeg`, `nodejs`, and Python 3.11 for deployment (`Dockerfile`). |

---

## Architecture & Workflow

```mermaid
flowchart TD
    A["Input: YouTube URL / Uploaded File / Local Path"] --> B["Audio Processor<br/>yt-dlp + FFmpeg + pydub"]
    B --> C["16 kHz Mono WAV<br/>10-minute chunks"]
    C --> D{"Language?"}
    D -->|english| E["Local Whisper<br/>(small model)"]
    D -->|hinglish| F["Sarvam AI API<br/>(25s pieces -> English)"]
    E --> G["Full Transcript"]
    F --> G

    G --> H["Title & Map-Reduce Summary<br/>(core/summarizer.py)"]
    G --> I["Action Items, Decisions, Questions<br/>(core/extractor.py)"]
    G --> J["Chunk (500 chars) + Embed<br/>all-MiniLM-L6-v2 -> ChromaDB"]

    J --> K["RAG Chain<br/>(core/rag_engine.py)"]
    H --> L["Streamlit UI / CLI Output + .md Report"]
    I --> L
    K --> M["Interactive Meeting Q&A Chat"]
```

---

## How Everything Works Step-by-Step

### 1. Audio Acquisition & Normalization (`utils/audio_processor.py`)
- `process_input(source)` detects whether the input is an HTTP(S) URL or a local media file.
- For YouTube URLs, `download_youtube_audio()` uses `yt-dlp` (with Node.js `js_runtimes` + `ejs:github` challenge solving and `FFmpegExtractAudio`) to extract `.wav` audio into `downloads/`.
- `convert_to_wav()` standardizes the audio to **16 kHz mono WAV** (optimal for Whisper and STT APIs).
- `chunk_audio()` splits the WAV into **10-minute chunks** so long videos do not overwhelm memory or transcription limits.

### 2. Language-Routed Transcription (`core/transcriber.py`)
- `transcribe_all(chunks, language)` routes each chunk based on the chosen language:
  - **`english`**: Lazily loads the local OpenAI Whisper model (`WHISPER_MODEL`, default `small`) with automatic FP16/FP32 selection (`fp16=torch.cuda.is_available()`) and transcribes each chunk.
  - **`hinglish`**: Splits each chunk into **25-second WAV pieces** (to respect Sarvam's ≤30s synchronous API limit), sends each piece to `https://api.sarvam.ai/speech-to-text-translate` using `SARVAM_STT_MODEL` (`saaras:v2.5`), cleans up temporary piece files, and concatenates the translated English transcript.

### 3. Title Generation & Map-Reduce Summarization (`core/summarizer.py`)
- `generate_title()` reads the opening portion of the transcript (`transcript[:2000]`) and generates a concise title (up to 8 words).
- `summarize()` splits the full transcript with `RecursiveCharacterTextSplitter` (`chunk_size=3000`, `chunk_overlap=200`), summarizes each section (**Map**), and combines those partial summaries into a structured bullet-point final summary (**Reduce**).

### 4. Structured Insight Extraction (`core/extractor.py`)
- Uses low-temperature (`0.18`) Groq LCEL chains via `core/llm.py` to extract three distinct lists from the transcript:
  - `extract_action_items()` → Task description, Owner, and Deadline.
  - `extract_key_decisions()` → Numbered list of decisions made.
  - `extract_questions()` → Unresolved questions or topics needing follow-up.

### 5. Vector Store & Transcript-Grounded RAG (`core/vector_store.py`, `core/rag_engine.py`)
- `build_vector_store()` splits the transcript into `500`-character chunks (`50`-character overlap), embeds them locally on CPU with `all-MiniLM-L6-v2`, clears any stale records in the `meeting_transcript` Chroma collection, and inserts the new chunks into `vector_db/`.
- `build_rag_chain()` wires a similarity retriever (`k=4`) into an LCEL prompt that instructs the Groq LLM to answer **strictly** from the retrieved transcript context (and explicitly say when information is missing rather than hallucinating).

### 6. Interfaces (`app.py` & `main.py`)
- **`main.py`**: Exports the shared `run_pipeline(source, language, on_step)` orchestrator and `format_report_markdown(result)` helper, and provides an interactive CLI + terminal RAG chat loop.
- **`app.py`**: Provides the Streamlit UI with three input modes (**YouTube URL**, **Upload file**, **Local path**), live step-by-step progress (`st.status` + sidebar tracker), structured cards, a downloadable `.md` report, starter question pills, and an interactive chat interface.

---

## Project Structure

```text
AI-VIDEO-ASSISTANT/
├── app.py                   # Streamlit web application
├── main.py                  # Shared pipeline orchestrator & interactive CLI
├── test.py                  # Quick end-to-end script for testing pipeline stages
├── requirements.txt         # Python dependencies
├── Dockerfile               # Container build for Hugging Face Spaces / Docker
├── .dockerignore            # Files excluded from Docker build context
├── .gitignore               # Ignores .env, .venv/, downloads/, vector_db/, caches
├── .streamlit/
│   └── config.toml          # Dark theme and typography configuration
├── core/
│   ├── llm.py               # Groq ChatGroq client factory
│   ├── transcriber.py       # Whisper (English) & Sarvam AI (Hinglish) STT
│   ├── summarizer.py        # Title generation & map-reduce summarization
│   ├── extractor.py         # Action items, decisions, and open questions chains
│   ├── vector_store.py      # ChromaDB + HuggingFace embeddings management
│   └── rag_engine.py        # LCEL RAG pipeline & Q&A helper
└── utils/
    └── audio_processor.py   # yt-dlp download, 16 kHz mono conversion, chunking
```

---

## Local Setup & Usage

### Prerequisites
- **Python 3.11+** (recommended)
- **FFmpeg** (`ffmpeg` and `ffprobe` available on `PATH`)
- **Node.js** (used by `yt-dlp` for YouTube JS challenge resolution)
- **API Keys**:
  - `GROQ_API_KEY` (required for LLM summarization, extraction, and RAG)
  - `SARVAM_API_KEY` (required only for `hinglish` transcription)

### 1. Install Dependencies
```powershell
uv venv
uv pip install -r requirements.txt
```

### 2. Configure Environment Variables
Create a `.env` file in the project root:
```env
GROQ_API_KEY=your_groq_api_key
GROQ_MODEL=openai/gpt-oss-20b
WHISPER_MODEL=small
SARVAM_API_KEY=your_sarvam_api_key
SARVAM_STT_MODEL=saaras:v2.5
```

### 3. Run the Streamlit Web App
```powershell
uv run streamlit run app.py
```

### 4. Or Run via CLI
```powershell
uv run python main.py
```

---

## Deployment (Streamlit Community Cloud)

The application is deployed and accessible at:
- **Live URL:** https://harsh-raj-jordan-ai-video-assistant-app-dtprji.streamlit.app/

### Deployment Configuration
1. **Repository Entrypoint:** `app.py` with dependencies in `requirements.txt` and theme settings in `.streamlit/config.toml`.
2. **System Packages (`packages.txt`):** Ensure `ffmpeg` and `nodejs` are included for audio extraction/conversion (`yt-dlp` and `pydub`).
3. **Secrets Management:** Configure your API keys and model settings under **App settings → Secrets** in Streamlit Community Cloud:
   ```toml
   GROQ_API_KEY = "your_groq_api_key"
   GROQ_MODEL = "openai/gpt-oss-20b"
   WHISPER_MODEL = "small"
   SARVAM_API_KEY = "your_sarvam_api_key"
   SARVAM_STT_MODEL = "saaras:v2.5"
   ```
