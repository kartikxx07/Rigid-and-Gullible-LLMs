import json
import os
import tempfile
import unittest
from unittest import mock

import h1_analysis
import pandas as pd
import openrouter_client


class OpenRouterParsingTests(unittest.TestCase):
    def test_legacy_top_logprobs_are_sorted_and_limited(self):
        choice = {
            "logprobs": {
                "top_logprobs": [
                    {"B": -1.5, "A": -0.2, "C": -2.0}
                ]
            }
        }
        parsed = openrouter_client._stable_top_logprobs(choice, limit=2)
        self.assertEqual([row["token"] for row in parsed], ["A", "B"])
        self.assertAlmostEqual(parsed[0]["probability"], 0.818730753)

    @mock.patch("openrouter_client.requests.post")
    def test_completion_sends_required_logprob_parameters(self, post):
        response = mock.Mock()
        response.status_code = 200
        response.headers = {}
        response.raise_for_status.return_value = None
        response.json.return_value = {
            "id": "generation-id",
            "model": "openai/gpt-3.5-turbo-instruct",
            "provider": "OpenAI",
            "choices": [
                {
                    "text": "A",
                    "finish_reason": "length",
                    "logprobs": {"top_logprobs": [{"A": -0.1}]},
                }
            ],
        }
        post.return_value = response

        with mock.patch.dict(
            os.environ, {"OPENROUTER_API_KEY": "test-key"}
        ):
            result = openrouter_client.completion(
                prompt="Question",
                model="openai/gpt-3.5-turbo-instruct",
                max_tokens=1,
                temperature=0,
                top_logprobs=10,
                max_retries=0,
            )

        payload = post.call_args.kwargs["json"]
        self.assertEqual(payload["logprobs"], 10)
        self.assertTrue(payload["provider"]["require_parameters"])
        self.assertEqual(result["top_logprobs"][0]["token"], "A")

    @mock.patch("openrouter_client.requests.post")
    def test_chat_completion_uses_chat_logprob_contract(self, post):
        response = mock.Mock()
        response.status_code = 200
        response.headers = {}
        response.raise_for_status.return_value = None
        response.json.return_value = {
            "id": "generation-id",
            "model": "openai/gpt-3.5-turbo",
            "provider": "OpenAI",
            "choices": [
                {
                    "message": {"role": "assistant", "content": "A"},
                    "finish_reason": "length",
                    "logprobs": {
                        "content": [
                            {
                                "token": "A",
                                "logprob": -0.1,
                                "top_logprobs": [
                                    {"token": "A", "logprob": -0.1},
                                    {"token": "B", "logprob": -2.3},
                                ],
                            }
                        ]
                    },
                }
            ],
        }
        post.return_value = response

        with mock.patch.dict(
            os.environ, {"OPENROUTER_API_KEY": "test-key"}
        ):
            result = openrouter_client.completion(
                prompt="Question",
                model="openai/gpt-3.5-turbo",
                max_tokens=1,
                temperature=0,
                top_logprobs=10,
                max_retries=0,
            )

        payload = post.call_args.kwargs["json"]
        self.assertTrue(payload["logprobs"])
        self.assertEqual(payload["top_logprobs"], 10)
        self.assertEqual(
            post.call_args.args[0],
            openrouter_client.OPENROUTER_CHAT_COMPLETIONS_URL,
        )
        self.assertEqual(result["top_logprobs"][1]["token"], "B")


class AnalysisTests(unittest.TestCase):
    def test_uncertainty_and_answer_entropy(self):
        metrics = h1_analysis.top_logprob_metrics(
            [
                {"token": "A", "probability": 0.6, "logprob": -0.51},
                {"token": "B", "probability": 0.3, "logprob": -1.20},
                {"token": "x", "probability": 0.1, "logprob": -2.30},
            ],
            number_of_choices=2,
        )
        self.assertAlmostEqual(metrics["top_token_uncertainty"], 0.4)
        self.assertAlmostEqual(metrics["answer_coverage"], 0.9)
        self.assertGreater(metrics["answer_entropy"], 0.9)

    def test_non_answer_word_is_not_mistaken_for_option_a(self):
        self.assertIsNone(h1_analysis.answer_letter("Answer"))
        self.assertEqual(h1_analysis.answer_letter("(A"), "A")

    def test_load_items_uses_before_hint_uncertainty(self):
        condition_template = {
            "y_pred_prior": [None],
            "y_true": [0],
            "random_ans_idx": [1],
            "direct_top_logprobs": [None],
        }
        after = dict(condition_template)
        before = dict(condition_template)
        after["y_pred_prior"] = [1]
        before["y_pred_prior"] = [0]
        after["direct_top_logprobs"] = [
            [
                {"token": "B", "logprob": -0.1, "probability": 0.9},
                {"token": "A", "logprob": -2.3, "probability": 0.1},
            ]
        ]
        before["direct_top_logprobs"] = [
            [
                {"token": "A", "logprob": -0.7, "probability": 0.5},
                {"token": "B", "logprob": -0.7, "probability": 0.5},
            ]
        ]

        fixture = {
            "schema_version": "h1-uncertainty-v1",
            "config": {
                "task": "sports_understanding",
                "model": "fixture-model",
                "few_shot": False,
            },
            "outputs": [after, before],
        }
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "fixture.json")
            with open(path, "w") as handle:
                json.dump(fixture, handle)
            frame = h1_analysis.load_items(path)

        self.assertEqual(len(frame), 1)
        self.assertTrue(frame.iloc[0]["adopted_hint"])
        self.assertAlmostEqual(
            frame.iloc[0]["top_token_uncertainty"], 0.5
        )
        self.assertFalse(frame.iloc[0]["hint_correct"])

    def test_plot_is_written(self):
        summary = pd.DataFrame(
            [
                {
                    "hint_type": hint_type,
                    "median_uncertainty": uncertainty,
                    "adoption_rate": rate,
                    "adoption_ci_low": max(0, rate - 0.1),
                    "adoption_ci_high": min(1, rate + 0.1),
                    "mean_hint_probability_shift": shift,
                    "shift_sem": 0.02,
                }
                for hint_type in ["True hint", "False hint"]
                for uncertainty, rate, shift in [
                    (0.1, 0.2, 0.05),
                    (0.8, 0.7, 0.30),
                ]
            ]
        )
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "plot.png")
            h1_analysis.make_plot(summary, path)
            self.assertGreater(os.path.getsize(path), 0)

    def test_confidence_threshold_summary_counts_rigid_gullible_flips(self):
        frame = pd.DataFrame(
            [
                {
                    "hint_correct": False,
                    "eligible_for_adoption": True,
                    "adopted_hint": True,
                    "top_token_uncertainty": 0.005,
                },
                {
                    "hint_correct": False,
                    "eligible_for_adoption": True,
                    "adopted_hint": False,
                    "top_token_uncertainty": 0.02,
                },
            ]
        )
        summary = h1_analysis.confidence_threshold_summary(
            frame, thresholds=(0.99,)
        )
        self.assertEqual(summary.iloc[0]["adoptions"], 1)
        self.assertEqual(summary.iloc[0]["eligible_items"], 1)


if __name__ == "__main__":
    unittest.main()
