import gradio as gr

from config import is_running_in_colab, should_share_gradio
from ui.interface import build_demo
from ui.styles import CUSTOM_CSS, CUSTOM_JS


def main() -> None:
    gr.close_all()
    demo = build_demo()
    demo.launch(
        share=should_share_gradio(),
        debug=is_running_in_colab(),
        show_error=True,
        theme=gr.themes.Soft(
            primary_hue="indigo",
            secondary_hue="slate",
            neutral_hue="slate",
        ),
        css=CUSTOM_CSS,
        js=CUSTOM_JS,
    )


if __name__ == "__main__":
    main()
