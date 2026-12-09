import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from agent.study_agent import (
    agent_conversation_history,
    gradio_agent,
    gradio_agent_stream,
    reset_agent_conversation,
    study_agent,
)
from schemas import Quiz, QuizQuestion, ToolArguments, ToolDecision
from ui.interface import build_demo, new_chat, send_message


class TestAgentAndGradioIntegration(unittest.TestCase):
    def setUp(self):
        reset_agent_conversation()

    @patch("agent.study_agent.ask_ai", return_value="Hello! Ready to study.")
    @patch("agent.study_agent.select_tool")
    def test_study_agent_general_chat_and_memory_reset(self, mock_select, mock_ask):
        mock_select.return_value = ToolDecision(
            use_tool=False,
            tool_name="none",
            response_language="English",
            arguments=ToolArguments(),
        )
        reply = study_agent("Hello!")
        self.assertEqual(reply, "Hello! Ready to study.")
        self.assertEqual(len(agent_conversation_history), 2)

        reset_agent_conversation()
        self.assertEqual(len(agent_conversation_history), 0)

    @patch("agent.study_agent.select_tool", side_effect=RuntimeError("429 RESOURCE_EXHAUSTED"))
    def test_study_agent_handles_api_error_without_corrupting_history(self, _mock_select):
        reply = study_agent("Explain CNNs")
        self.assertIn("rate limit", reply.lower())
        self.assertEqual(len(agent_conversation_history), 0)

    @patch("agent.study_agent.ask_ai_stream", return_value=iter(["Part 1. ", "Part 2."]))
    @patch("agent.study_agent.select_tool")
    def test_gradio_streaming_explain_propagates_arabic_language(self, mock_select, mock_stream):
        mock_select.return_value = ToolDecision(
            use_tool=True,
            tool_name="explain_concept",
            response_language="Arabic",
            arguments=ToolArguments(concept="LLMs", level="Beginner"),
        )
        yields = list(send_message("اشرح ال LLMs", []))

        # Pending yield + 2 streamed chunks + final state yield + unlock yield
        self.assertGreaterEqual(len(yields), 4)

        # Immediate feedback locks input & button
        pending_disp, pending_state, pending_inp, pending_btn = yields[0]
        self.assertEqual(pending_disp[-1]["content"], "Thinking...")
        self.assertEqual(pending_state, [])
        self.assertFalse(pending_inp["interactive"])
        self.assertFalse(pending_btn["interactive"])

        # Final yield unlocks input & button and commits state
        final_disp, final_state, final_inp, final_btn = yields[-1]
        self.assertEqual(final_disp[-1]["content"], "Part 1. Part 2.")
        self.assertEqual(final_state, final_disp)
        self.assertTrue(final_inp["interactive"])
        self.assertTrue(final_btn["interactive"])

        prompt_sent = mock_stream.call_args[0][0]
        self.assertIn("Arabic", prompt_sent)

    @patch("agent.study_agent.generate_quiz")
    @patch("agent.study_agent.select_tool")
    def test_gradio_streaming_quiz_generation(self, mock_select, mock_quiz):
        mock_select.return_value = ToolDecision(
            use_tool=True,
            tool_name="generate_quiz",
            response_language="English",
            arguments=ToolArguments(text="Supervised learning uses labeled data.", num_questions=1),
        )
        mock_quiz.return_value = Quiz(
            questions=[
                QuizQuestion(
                    question="What does supervised learning use?",
                    options=["A. Labeled data", "B. No data", "C. Random noise", "D. Unlabeled data"],
                    correct_answer="Labeled data",
                    explanation="It trains on labeled examples.",
                )
            ]
        )
        display_hist, state_hist = gradio_agent("Generate 1 quiz question", [])
        self.assertEqual(len(state_hist), 2)
        self.assertIn("A. Labeled data", display_hist[-1]["content"])
        self.assertNotIn("A. A.", display_hist[-1]["content"])

    @patch("agent.study_agent.ask_ai_stream", return_value=iter(["Please share the text to summarize."]))
    @patch("agent.study_agent.select_tool")
    def test_missing_tool_argument_falls_back_gracefully(self, mock_select, _mock_stream):
        mock_select.return_value = ToolDecision(
            use_tool=True,
            tool_name="summarize_text",
            response_language="English",
            arguments=ToolArguments(text=None),
        )
        display_hist, state_hist = gradio_agent("Summarize this", [])
        self.assertEqual(len(state_hist), 2)
        self.assertIn("share the text", display_hist[-1]["content"].lower())

    @patch("agent.study_agent.select_tool", side_effect=TimeoutError("Request timed out"))
    def test_send_message_error_keeps_history_clean_and_unlocks_ui(self, _mock_select):
        existing = [
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Hello!"},
        ]
        yields = list(send_message("Explain RNNs", existing))
        final_disp, final_state, final_inp, final_btn = yields[-1]

        self.assertEqual(len(final_disp), 4)
        self.assertIn("too long", final_disp[-1]["content"].lower())
        self.assertEqual(final_state, existing)
        self.assertTrue(final_inp["interactive"])
        self.assertTrue(final_btn["interactive"])

    def test_send_message_empty_and_invalid_history(self):
        yields = list(send_message("   ", "corrupted-state"))
        self.assertEqual(len(yields), 1)
        self.assertEqual(yields[0][0], [])
        self.assertEqual(yields[0][1], [])
        self.assertTrue(yields[0][3]["interactive"])

    def test_new_chat_resets_everything(self):
        cb, st, inp, btn = new_chat()
        self.assertEqual(cb, [])
        self.assertEqual(st, [])
        self.assertEqual(inp["value"], "")
        self.assertTrue(inp["interactive"])
        self.assertTrue(btn["interactive"])

    def test_gradio_blocks_prevents_duplicate_requests_and_cancels_on_new_chat(self):
        demo = build_demo()
        send_fns = [fn for fn in demo.fns.values() if fn.fn is send_message]
        self.assertEqual(len(send_fns), 2)

        for sf in send_fns:
            self.assertEqual(sf.concurrency_limit, 1)
            self.assertEqual(sf.concurrency_id, "chat_turn")

        send_ids = {sf._id for sf in send_fns}
        all_cancels = {cid for fn in demo.fns.values() for cid in fn.cancels}
        self.assertTrue(send_ids.issubset(all_cancels))


if __name__ == "__main__":
    unittest.main()
