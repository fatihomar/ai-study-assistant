import json
import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config
from agent.router import execute_tool, select_tool
from schemas import Quiz, QuizQuestion, ToolArguments, ToolDecision
from tools.chat import conversation_history, reset_conversation, study_chat
from tools.explain import explain_concept
from tools.quiz import generate_quiz
from tools.registry import AVAILABLE_TOOLS, TOOL_DESCRIPTIONS
from tools.summarize import summarize_text
from utils.formatting import (
    format_conversation_context,
    format_quiz_result,
    handle_user_error,
    sanitize_history,
)
from utils.language import detect_language


class TestLanguageAndFormatting(unittest.TestCase):
    def test_detect_language(self):
        self.assertEqual(detect_language("اشرح ال LLMs"), "Arabic")
        self.assertEqual(detect_language("LLMs nedir??"), "Turkish")
        self.assertEqual(detect_language("Makine öğrenmesi açıkla"), "Turkish")
        self.assertEqual(detect_language("Explain Neural Networks"), "English")
        self.assertEqual(detect_language(""), "English")
        self.assertEqual(detect_language(None), "English")

    def test_sanitize_history_handles_invalid_structures(self):
        self.assertEqual(sanitize_history(None), [])
        self.assertEqual(sanitize_history("not-a-list"), [])
        messy = [
            {"role": "user", "content": "Hello"},
            {"role": "system", "content": "ignored"},
            "bad-entry",
            {"role": "assistant", "content": None},
            {"role": "assistant", "content": "   "},
            {"role": "assistant", "content": "Hi there!"},
        ]
        self.assertEqual(
            sanitize_history(messy),
            [
                {"role": "user", "content": "Hello"},
                {"role": "assistant", "content": "Hi there!"},
            ],
        )

    def test_format_conversation_context_bounds_messages_and_length(self):
        history = [
            {"role": "user" if i % 2 == 0 else "assistant", "content": f"m{i}-" + "a" * 1500}
            for i in range(14)
        ]
        ctx = format_conversation_context(history, max_messages=6, max_chars_per_message=100)
        lines = ctx.split("\n")
        self.assertEqual(len(lines), 6)
        self.assertTrue(all(len(line) <= 120 for line in lines))
        self.assertNotIn("\\n", ctx)

    def test_format_quiz_result_strips_duplicate_labels(self):
        quiz = Quiz(
            questions=[
                QuizQuestion(
                    question="What is ML?",
                    options=["A. Supervised", "B) Unsupervised", "Reinforcement", "D: All"],
                    correct_answer="All",
                    explanation="ML includes all three.",
                )
            ]
        )
        rendered = format_quiz_result(quiz)
        self.assertIn("A. Supervised\n", rendered)
        self.assertNotIn("A. A.", rendered)
        self.assertIn("B. Unsupervised\n", rendered)
        self.assertNotIn("B. B)", rendered)
        self.assertIn("D. All\n", rendered)
        self.assertNotIn("D. D:", rendered)

    def test_handle_user_error_hides_secrets_and_internals(self):
        secret_err = RuntimeError("401 UNAUTHENTICATED: bad api_key=SECRET_KEY_12345")
        msg = handle_user_error(secret_err, context="unit_test")
        self.assertNotIn("SECRET_KEY_12345", msg)
        self.assertIn("not properly configured", msg.lower())

        timeout_msg = handle_user_error(TimeoutError("read timed out"), context="unit_test")
        self.assertIn("too long", timeout_msg.lower())

        rate_msg = handle_user_error(RuntimeError("429 RESOURCE_EXHAUSTED"), context="unit_test")
        self.assertIn("rate limit", rate_msg.lower())


class TestToolsAndRegistry(unittest.TestCase):
    def test_tool_registry_completeness(self):
        expected = {"explain_concept", "summarize_text", "generate_quiz"}
        self.assertEqual(set(AVAILABLE_TOOLS.keys()), expected)
        self.assertEqual({d["name"] for d in TOOL_DESCRIPTIONS}, expected)

    @patch("tools.explain.ask_ai", return_value="Mock explanation")
    def test_explain_concept_validation_and_success(self, mock_ask):
        self.assertIn("specify the concept", explain_concept(None).lower())
        self.assertIn("specify the concept", explain_concept("   ").lower())
        self.assertIn("too long", explain_concept("x" * (config.MAX_USER_INPUT_CHARS + 1)).lower())

        res = explain_concept("Overfitting", level="Advanced", language="Arabic")
        self.assertEqual(res, "Mock explanation")
        prompt_sent = mock_ask.call_args[0][0]
        self.assertIn("Arabic", prompt_sent)
        self.assertIn("Advanced", prompt_sent)

    @patch("tools.summarize.ask_ai", return_value="Mock summary")
    def test_summarize_text_validation_and_success(self, mock_ask):
        self.assertIn("provide the study material", summarize_text(None).lower())
        self.assertIn("too long", summarize_text("y" * (config.MAX_USER_INPUT_CHARS + 1)).lower())

        res = summarize_text("ML learns from data.", summary_length="Short", language="English")
        self.assertEqual(res, "Mock summary")
        self.assertIn("Short", mock_ask.call_args[0][0])

    @patch("tools.quiz.generate_structured")
    def test_generate_quiz_validation_and_clamping(self, mock_gen):
        sample_quiz = Quiz(
            questions=[
                QuizQuestion(
                    question="Q1?",
                    options=["O1", "O2", "O3", "O4"],
                    correct_answer="O1",
                    explanation="Exp",
                )
            ]
        )
        mock_gen.return_value = sample_quiz

        with self.assertRaises(ValueError):
            generate_quiz("")
        with self.assertRaises(ValueError):
            generate_quiz("z" * (config.MAX_USER_INPUT_CHARS + 1))

        res = generate_quiz("Supervised learning uses labels.", num_questions=99)
        self.assertEqual(len(res.questions), 1)
        self.assertIn(f"Generate exactly {config.MAX_QUIZ_QUESTIONS} questions.", mock_gen.call_args.kwargs["prompt"])

        generate_quiz("Supervised learning uses labels.", num_questions=0)
        self.assertIn("Generate exactly 1 questions.", mock_gen.call_args.kwargs["prompt"])

    @patch("tools.chat.ask_ai")
    def test_study_chat_memory_and_error_safety(self, mock_ask):
        reset_conversation()
        self.assertIn("enter a question", study_chat("   ").lower())

        mock_ask.return_value = "Node.js runs JavaScript."
        reply = study_chat("What is Node.js?")
        self.assertEqual(reply, "Node.js runs JavaScript.")
        self.assertEqual(len(conversation_history), 2)

        mock_ask.side_effect = TimeoutError("timed out")
        err_reply = study_chat("Give an example")
        self.assertIn("too long", err_reply.lower())
        self.assertEqual(len(conversation_history), 2)
        reset_conversation()
        self.assertEqual(len(conversation_history), 0)


class TestRouterAndConfig(unittest.TestCase):
    @patch("agent.router.generate_structured")
    def test_select_tool_returns_structured_decision(self, mock_gen):
        expected = ToolDecision(
            use_tool=True,
            tool_name="explain_concept",
            response_language="Arabic",
            arguments=ToolArguments(concept="LLMs", level="Beginner"),
        )
        mock_gen.return_value = expected
        decision = select_tool("اشرح ال LLMs")
        self.assertEqual(decision, expected)

    def test_execute_tool_handles_missing_args_and_none(self):
        none_dec = ToolDecision(use_tool=False, tool_name="none", arguments=ToolArguments())
        self.assertEqual(execute_tool(none_dec), "No tool was selected.")

        missing_concept = ToolDecision(
            use_tool=True, tool_name="explain_concept", arguments=ToolArguments(concept=None)
        )
        self.assertIn("which concept", execute_tool(missing_concept).lower())

        missing_text = ToolDecision(
            use_tool=True, tool_name="summarize_text", arguments=ToolArguments(text=None)
        )
        self.assertIn("provide the study material", execute_tool(missing_text).lower())

        missing_quiz = ToolDecision(
            use_tool=True, tool_name="generate_quiz", arguments=ToolArguments()
        )
        self.assertIn("topic or study material", execute_tool(missing_quiz).lower())

    def test_should_share_gradio_respects_env(self):
        with patch.dict(os.environ, {"GRADIO_SHARE": "true"}):
            self.assertTrue(config.should_share_gradio())
        with patch.dict(os.environ, {"GRADIO_SHARE": "false"}):
            self.assertFalse(config.should_share_gradio())


if __name__ == "__main__":
    unittest.main()
