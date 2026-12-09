from typing import Any
import gradio as gr

from agent.study_agent import gradio_agent_stream
from utils.formatting import handle_user_error, sanitize_history


def send_message(message: str | None, history: Any):
    """Stream assistant responses into Gradio while locking duplicate submissions."""
    clean_state = sanitize_history(history)
    clean_message = (message or "").strip()

    if not clean_message:
        yield (
            clean_state,
            clean_state,
            gr.update(value="", interactive=True),
            gr.update(interactive=True),
        )
        return

    pending_display = clean_state + [
        {"role": "user", "content": clean_message},
        {"role": "assistant", "content": "Thinking..."},
    ]
    yield (
        pending_display,
        clean_state,
        gr.update(value="", interactive=False),
        gr.update(interactive=False),
    )

    final_display = pending_display
    final_state = clean_state

    try:
        for partial_display, partial_state in gradio_agent_stream(
            clean_message, clean_state
        ):
            final_display = partial_display
            final_state = partial_state
            yield (
                partial_display,
                partial_state,
                gr.update(value="", interactive=False),
                gr.update(interactive=False),
            )
    except Exception as error:
        safe_error = handle_user_error(error, context="send_message")
        final_display = clean_state + [
            {"role": "user", "content": clean_message},
            {"role": "assistant", "content": safe_error},
        ]
        final_state = clean_state

    yield (
        final_display,
        final_state,
        gr.update(value="", interactive=True),
        gr.update(interactive=True),
    )


def new_chat():
    """Reset chatbot display, conversation state, and re-enable controls."""
    return (
        [],
        [],
        gr.update(value="", interactive=True),
        gr.update(interactive=True),
    )


def fill_explain_prompt():
    return gr.update(value="Explain LLMs in simple terms")


def fill_summarize_prompt():
    return gr.update(value="Summarize this study material: ")


def fill_quiz_prompt():
    return gr.update(value="Generate 5 quiz questions about: ")


def build_demo() -> gr.Blocks:
    """Construct and return the configured Gradio Blocks interface."""
    with gr.Blocks() as demo:

        with gr.Row(elem_classes=["top-bar"]):
            with gr.Column(scale=7, min_width=260):
                gr.Markdown(
                    """
                    # 🎓 AI Study Assistant
                    Explain concepts · Summarize study materials · Generate quizzes — in Arabic, English, or Turkish
                    """,
                    elem_classes=["brand-title"],
                )

            with gr.Column(scale=2, min_width=140):
                new_chat_button = gr.Button(
                    "＋ New Chat",
                    variant="secondary",
                    elem_classes=["new-chat-btn"],
                )

        with gr.Row(elem_classes=["quick-actions"]):
            explain_btn = gr.Button(
                "📘 Explain a Concept",
                elem_classes=["starter-btn"],
            )
            summarize_btn = gr.Button(
                "📝 Summarize Material",
                elem_classes=["starter-btn"],
            )
            quiz_btn = gr.Button(
                "🧠 Generate a Quiz",
                elem_classes=["starter-btn"],
            )

        chatbot = gr.Chatbot(
            show_label=False,
            height=480,
            layout="bubble",
            autoscroll=True,
            elem_classes=["chat-panel"],
        )

        history_state = gr.State([])

        with gr.Row(elem_classes=["composer-row"]):
            user_input = gr.Textbox(
                placeholder="Ask me anything about your studies (Arabic, English, or Turkish)...",
                show_label=False,
                container=False,
                lines=1,
                max_lines=4,
                scale=8,
                elem_classes=["composer"],
            )

            send_button = gr.Button(
                "Send ➤",
                variant="primary",
                scale=1,
                min_width=120,
                elem_classes=["primary-btn"],
            )

        explain_btn.click(
            fn=fill_explain_prompt, inputs=[], outputs=[user_input], queue=False
        )
        summarize_btn.click(
            fn=fill_summarize_prompt, inputs=[], outputs=[user_input], queue=False
        )
        quiz_btn.click(
            fn=fill_quiz_prompt, inputs=[], outputs=[user_input], queue=False
        )

        send_click_event = send_button.click(
            fn=send_message,
            inputs=[user_input, history_state],
            outputs=[chatbot, history_state, user_input, send_button],
            concurrency_limit=1,
            concurrency_id="chat_turn",
            queue=True,
        )

        submit_event = user_input.submit(
            fn=send_message,
            inputs=[user_input, history_state],
            outputs=[chatbot, history_state, user_input, send_button],
            concurrency_limit=1,
            concurrency_id="chat_turn",
            queue=True,
        )

        new_chat_button.click(
            fn=new_chat,
            inputs=[],
            outputs=[chatbot, history_state, user_input, send_button],
            cancels=[send_click_event, submit_event],
            queue=False,
        )

    return demo
