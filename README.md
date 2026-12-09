# AI Study Assistant

An applied AI tutoring application powered by **Google Gemini** (`google-genai`), **Pydantic**, and **Gradio**. It helps students understand academic concepts, summarize study materials, generate structured multiple-choice quizzes, and hold multi-turn study conversations in **English, Arabic, and Turkish**.

---

## 1. Project Overview

**AI Study Assistant** evolved from a step-by-step educational Jupyter Notebook into a modular, maintainable Python application. Instead of hardcoding a single prompt, it uses a **structured-output AI Agent** that inspects each user request, selects the appropriate study tool via a Pydantic schema (`ToolDecision`), validates tool arguments, and streams responses back to a responsive Gradio chat interface.

---

## 2. Main Features

- **Concept Explanation (`explain_concept`)**: Explains academic topics at **Beginner**, **Intermediate**, or **Advanced** depth using a structured 4-part format (Definition, How it works, Practical example, Key takeaways).
- **Material Summarization (`summarize_text`)**: Produces grounded summaries (**Short**, **Medium**, or **Long**) using only the provided study material.
- **Structured Quiz Generation (`generate_quiz`)**: Generates validated multiple-choice quizzes using Pydantic schemas (`Quiz`, `QuizQuestion`) with clean `A–D` options, correct answers, and explanations.
- **Multi-Turn Study Chat (`study_chat` & Agent Memory)**: Maintains bounded conversation context for follow-up questions while preventing history corruption on errors.
- **Structured-Output AI Agent**: Routes requests automatically between tools and general conversation without external agent frameworks.
- **Live Streaming & Multilingual Support**: Streams responses chunk-by-chunk via Gemini's streaming API with automatic language detection and RTL/LTR direction switching for Arabic, English, and Turkish.
- **Resilient Gradio UI**: Immediate pending state (`Thinking...`), duplicate-request prevention (`concurrency_limit=1`), request cancellation on **New Chat**, and user-safe error messages.

---

## 3. Technologies Used

| Technology | Purpose |
|---|---|
| **Python 3.11+** | Core runtime and modular architecture |
| **Google GenAI SDK (`google-genai`)** | Gemini text generation, streaming, and JSON structured outputs |
| **Pydantic v2** | Strict schema validation for quiz outputs and agent tool decisions |
| **Gradio 6** | Interactive web chat UI, state management, queuing, and streaming |
| **python-dotenv** | Local environment variable loading from `.env` |
| **unittest / unittest.mock** | Automated unit and integration testing (standard library) |

---

## 4. Project Architecture

The application follows a strict one-way layered architecture with zero circular dependencies:

```text
app.py
  └── ui/interface.py (+ ui/styles.py)
        └── agent/study_agent.py
              ├── agent/router.py
              │     └── tools/registry.py
              │           ├── tools/explain.py
              │           ├── tools/summarize.py
              │           ├── tools/quiz.py
              │           └── tools/chat.py
              ├── prompts/templates.py
              ├── utils/language.py & utils/formatting.py
              ├── schemas.py
              └── llm/client.py
                    └── config.py (.env)
```

---

## 5. Project Structure

```text
AI_Study_Assistant/
├── app.py                  # Application entry point (launches Gradio)
├── config.py               # Environment config, timeouts, retries, logging, Colab detection
├── schemas.py              # Pydantic models (QuizQuestion, Quiz, ToolArguments, ToolDecision)
├── requirements.txt        # Python dependencies
├── .env.example            # Template for required environment variables
├── .gitignore              # Excludes .env, virtual environments, and caches
├── README.md               # Project documentation
│
├── ui/
│   ├── __init__.py
│   ├── interface.py        # Gradio Blocks layout, streaming send_message, new_chat, events
│   └── styles.py           # Custom CSS theme and RTL/LTR auto-direction JavaScript
│
├── agent/
│   ├── __init__.py
│   ├── router.py           # Structured tool selection (select_tool) and execution (execute_tool)
│   └── study_agent.py      # Agent orchestration (study_agent, gradio_agent_stream)
│
├── tools/
│   ├── __init__.py
│   ├── registry.py         # AVAILABLE_TOOLS mapping and TOOL_DESCRIPTIONS metadata
│   ├── explain.py          # Explain Concept feature
│   ├── summarize.py        # Summarize Text feature
│   ├── quiz.py             # Pydantic-validated Quiz Generator
│   └── chat.py             # Standalone Study Chat with conversation history
│
├── prompts/
│   ├── __init__.py
│   └── templates.py        # System instructions and prompt builder functions
│
├── utils/
│   ├── __init__.py
│   ├── language.py         # Language detection (Arabic, Turkish, English)
│   └── formatting.py       # History sanitization, bounded context, quiz & error formatting
│
├── llm/
│   ├── __init__.py
│   └── client.py           # Lazily initialized Gemini client, ask_ai, ask_ai_stream, generate_structured
│
└── tests/
    ├── __init__.py
    ├── test_unit.py        # Unit tests for tools, schemas, utilities, error handling, config
    └── test_integration.py # Integration tests for agent, streaming, Gradio wiring & concurrency
```

---

## 6. Installation Instructions

1. Navigate into the project directory:
   ```bash
   cd AI_Study_Assistant
   ```
2. Create and activate a Python virtual environment:
   - **Windows (PowerShell):**
     ```powershell
     python -m venv .venv
     .\.venv\Scripts\Activate.ps1
     ```
   - **macOS / Linux:**
     ```bash
     python3 -m venv .venv
     source .venv/bin/activate
     ```
3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

---

## 7. Environment Variable Configuration

Copy `.env.example` to `.env` and add your Google Gemini API key:

```env
AI_STUDY_KEY=your_gemini_api_key_here
# Optional overrides:
# GEMINI_MODEL=gemini-3.5-flash-lite
# GRADIO_SHARE=false
# LOG_LEVEL=INFO
```

> **Security Note:** `.env` is listed in `.gitignore`. Never commit API keys or secrets to version control. When running in Google Colab, `config.py` also supports reading `AI_STUDY_KEY` from Colab Secrets (`google.colab.userdata`).

---

## 8. How to Run the Application

Start the Gradio application with:

```bash
python app.py
```

Then open the local URL printed in your terminal (typically `http://127.0.0.1:7860`).

- Locally, `share` defaults to `False` for fast, reliable connections without tunnel drops.
- Inside Google Colab, `share` automatically defaults to `True` so the interface remains accessible.

---

## 9. How the AI Agent Works

Each user message follows a clean, predictable pipeline:

1. **Sanitize & Bound History**: `sanitize_history` validates state integrity and `format_conversation_context` keeps the most recent turns within safe character limits.
2. **Structured Tool Routing (`select_tool`)**: Gemini returns JSON validated against the Pydantic `ToolDecision` schema (`use_tool`, `tool_name`, `response_language`, and `arguments`).
3. **Language Resolution**: Deterministic script/keyword detection (`detect_language`) works together with `decision.response_language` so Arabic, Turkish, and English prompts always receive responses in the matching language.
4. **Validated Execution & Live Streaming**:
   - Missing required arguments gracefully fall back to asking the user for clarification.
   - `explain_concept`, `summarize_text`, and general study chat stream live chunks via `ask_ai_stream`.
   - `generate_quiz` returns a Pydantic-validated `Quiz` formatted cleanly with `format_quiz_result`.
5. **Safe State Commit**: User and assistant turns are committed to `history_state` only after a successful response; errors are logged for developers and shown safely in the UI without polluting conversation memory.

---

## 10. Explanation of Available Tools

| Tool Name | Module | Inputs | Behavior |
|---|---|---|---|
| `explain_concept` | `tools/explain.py` | `concept`, `level` (`Beginner`/`Intermediate`/`Advanced`), `language` | Explains a topic with Definition, How it works, Practical example, and Key takeaways |
| `summarize_text` | `tools/summarize.py` | `text`, `summary_length` (`Short`/`Medium`/`Long`), `language` | Summarizes provided study material into Main Idea, Key Points, Important Terms, and Short Recap |
| `generate_quiz` | `tools/quiz.py` | `text`, `num_questions` (clamped `1–15`), `language` | Generates multiple-choice questions validated with Pydantic `Quiz` / `QuizQuestion` |
| `study_chat` | `tools/chat.py` | `user_message` | Multi-turn tutor chat with bounded, error-safe conversation memory |

---

## 11. Testing Instructions

Run the complete automated unit and integration test suite (uses mocks for Gemini API calls so it runs fast and offline):

```bash
python -m unittest discover -s tests -v
```

To run unit tests or integration tests individually:

```bash
python -m unittest tests/test_unit.py -v
python -m unittest tests/test_integration.py -v
```

---

## 12. Known Limitations

- **Two-Step Routing Latency**: Because tool selection uses a structured Gemini call before generating the final response, each turn makes up to two API calls (mitigated by a compact router prompt, bounded context, and live streaming for the response).
- **In-Memory Session State**: Conversation history is kept per Gradio session in `gr.State` and is cleared when refreshing the page or clicking **New Chat** (no persistent database storage).
- **Input Size Limit**: Inputs are capped at `20,000` characters (`MAX_USER_INPUT_CHARS` in `config.py`) to avoid latency spikes and token-limit failures; very long study texts should be summarized in sections.
- **No Document Ingestion / RAG**: File uploads, PDF parsing, embeddings, and vector retrieval are intentionally outside the scope of this project.
- **Quiz Generation Non-Streamed**: Quizzes require a complete JSON payload for Pydantic validation before rendering, so they display a status indicator until validation finishes.
