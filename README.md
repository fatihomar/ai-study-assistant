# 🎓 AI Study Assistant

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![Google Gemini](https://img.shields.io/badge/LLM-Google%20Gemini-4285F4?logo=google&logoColor=white)
![Pydantic](https://img.shields.io/badge/Validation-Pydantic%20v2-E92063)
![Gradio](https://img.shields.io/badge/UI-Gradio%206-FF7C00)
![Tests](https://img.shields.io/badge/Tests-51%20Passing-2EA44F)

A modular Applied AI tutoring application built with **Python**, **Google Gemini (`google-genai`)**, **Pydantic**, and **Gradio**. It uses a structured-output AI Agent, provider abstraction, native async support, and rule-based model routing to explain concepts, summarize notes, generate quizzes, and hold multilingual study conversations (**English, Arabic, and Turkish**).

---

## Features

- **Structured AI Agent** — Routes user messages via a Pydantic `ToolDecision` schema (`explain_concept`, `summarize_text`, `generate_quiz`, or general study chat).
- **Provider Abstraction (`llm/`)** — Isolates vendor SDK code (`google.genai`) inside `GeminiProvider` behind a unified `LLMProvider` contract with Dependency Injection and a Provider Factory.
- **Sync & Native Async APIs** — Full parity across `ask_ai`, `ask_ai_stream`, and `generate_structured` (plus `_async` counterparts via native `client.aio` without blocking the event loop).
- **Rule-Based Model Routing** — Maps tasks (`explain`, `summarize`, `quiz`, `chat`, `tool_routing`) to configurable models, temperatures, and providers via environment variables.
- **Responsive Gradio UI** — Live SSE streaming, duplicate-request protection (`concurrency_limit=1`), request cancellation on **New Chat**, and automatic RTL/LTR direction for Arabic/English.
- **Safe Error Handling** — Translates provider failures into unified `LLMError` types, logs diagnostics for developers, and keeps conversation history unpolluted.

---

## Architecture

```text
app.py
 └── ui/                  Gradio Blocks, streaming handlers, CSS & RTL/LTR JS
      └── agent/          Tool router (select_tool) & sync/async agent orchestration
           ├── tools/     explain, summarize, quiz, chat + tool registry
           ├── prompts/   System instructions & prompt builders
           ├── utils/     Language detection, history sanitization, error mapping
           └── llm/
                ├── client.py          Sync + Async Facade with Dependency Injection
                ├── router.py          Rule-based ModelRouter (task -> model/temp/provider)
                ├── factory.py         Provider registry & instantiation (LLM_PROVIDER)
                ├── base.py            LLMProvider ABC, ProviderConfig, LLMError hierarchy
                └── gemini_provider.py Sole module importing google.genai (sync + aio)
```

---

## Project Structure

```text
AI_Study_Assistant/
├── app.py                 # Application entry point
├── config.py              # Environment config, timeouts, retries, logging
├── schemas.py             # Pydantic models (Quiz, QuizQuestion, ToolDecision)
├── llm/                   # Provider abstraction, GeminiProvider, factory, router, facade
├── agent/                 # Structured tool selection and streaming agent
├── tools/                 # explain, summarize, quiz, chat, registry
├── prompts/               # Instructions and prompt templates
├── utils/                 # Language detection, formatting, error sanitization
├── ui/                    # Gradio interface and styling
└── tests/                 # 51 offline unit, integration, provider, async & router tests
```

---

## Quick Start

```bash
# 1. Clone and enter the project
git clone https://github.com/fatihomar/ai-study-assistant.git
cd ai-study-assistant

# 2. Create a virtual environment and install dependencies
python -m venv .venv
.\.venv\Scripts\Activate.ps1   # Windows PowerShell (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt

# 3. Configure environment variables
cp .env.example .env           # Add your AI_STUDY_KEY inside .env

# 4. Run the application
python app.py
```

Open the local URL printed in the terminal (default `http://127.0.0.1:7860`).

---

## Configuration

| Variable | Default | Description |
|---|---|---|
| `LLM_PROVIDER` | `gemini` | Active provider (`gemini`, or any registered provider) |
| `AI_STUDY_KEY` | *(required)* | Gemini API key (also checks `GEMINI_API_KEY` and Colab Secrets) |
| `GEMINI_MODEL` | `gemini-3.5-flash-lite` | Default model for Gemini |
| `LLM_MODEL_<TASK>` | *(fallback to default)* | Per-task model override (`EXPLAIN`, `SUMMARIZE`, `QUIZ`, `CHAT`, `TOOL_ROUTING`) |
| `LLM_PROVIDER_<TASK>` | *(fallback to default)* | Optional per-task provider override |
| `GRADIO_SHARE` | `false` (`true` in Colab) | Controls public Gradio share link |

---

## Programmatic Usage (Sync & Async)

```python
import asyncio
from llm import ask_ai, ask_ai_async, ask_ai_stream_async, generate_structured_async
from schemas import Quiz

# Synchronous call with automatic task routing
explanation = ask_ai("Explain overfitting simply.", task="explain")

# Non-blocking concurrent async calls + async streaming
async def main():
    text, quiz = await asyncio.gather(
        ask_ai_async("Explain transformers briefly.", task="explain"),
        generate_structured_async("Supervised learning uses labeled data.", Quiz, task="quiz"),
    )
    async for chunk in ask_ai_stream_async("Summarize this topic.", task="summarize"):
        print(chunk, end="", flush=True)
```

### Adding Another Provider (e.g., OpenAI)

1. Subclass `LLMProvider` in `llm/openai_provider.py` and map SDK errors to `LLMError`.
2. Register it in `llm/factory.py` with `register_provider("openai", ...)`.
3. Set `LLM_PROVIDER=openai` and `OPENAI_API_KEY=...` in `.env` — **no changes needed** in `tools/`, `agent/`, or `ui/`.

---

## Testing

All 51 automated tests use mocks and fake providers (fast, deterministic, zero API cost):

```bash
python -m unittest discover -s tests -v
```

---

## Scope & Notes

- **In-memory sessions:** Chat history lives in Gradio's `gr.State` per session (no database).
- **Input guardrails:** Inputs are capped at `20,000` characters; quiz length is clamped to `1–15` questions.
- **Focused scope:** Document upload / PDF ingestion / RAG are intentionally out of scope.
