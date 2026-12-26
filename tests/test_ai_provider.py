import os
import unittest
from unittest.mock import Mock, patch

import ai_provider


class AIProviderTests(unittest.TestCase):
    def test_freeai_uses_chat_completions_base_url_and_model(self):
        env = {
            "AI_PROVIDER": "freeai",
            "FREEAI_API_KEY": "fai_test_token",
            "FREEAI_MODEL": "auto/coding:free",
            "FREEAI_BASE_URL": "https://www.freeai.com/api/v1/",
        }
        config = ai_provider.get_provider_config(env)

        self.assertEqual(config["provider"], "freeai")
        self.assertEqual(config["endpoint"], "https://www.freeai.com/api/v1/chat/completions")
        self.assertEqual(config["model"], "auto/coding:free")
        self.assertEqual(config["key_env"], "FREEAI_API_KEY")

    def test_freeai_endpoint_is_not_duplicated(self):
        env = {
            "AI_PROVIDER": "freeai",
            "FREEAI_BASE_URL": "https://www.freeai.com/api/v1/chat/completions",
        }
        config = ai_provider.get_provider_config(env)
        self.assertEqual(
            config["endpoint"],
            "https://www.freeai.com/api/v1/chat/completions",
        )

    def test_chat_completion_text_supports_string_and_content_parts(self):
        self.assertEqual(
            ai_provider._extract_chat_completion_text({
                "choices": [{"message": {"content": "سلام"}}]
            }),
            "سلام",
        )
        self.assertEqual(
            ai_provider._extract_chat_completion_text({
                "choices": [{
                    "message": {
                        "content": [{"type": "text", "text": "بخش اول"}, {"text": "بخش دوم"}]
                    }
                }]
            }),
            "بخش اول\nبخش دوم",
        )

    @patch.dict(os.environ, {
        "AI_PROVIDER": "freeai",
        "FREEAI_API_KEY": "fai_test_token",
        "FREEAI_MODEL": "auto/coding:free",
        "FREEAI_BASE_URL": "https://www.freeai.com/api/v1",
    }, clear=True)
    @patch("ai_provider.requests.post")
    def test_freeai_request_uses_chat_payload(self, post):
        response = Mock()
        response.status_code = 200
        response.json.return_value = {
            "choices": [{"message": {"content": "پاسخ آزمایشی"}}]
        }
        post.return_value = response

        answer = ai_provider.complete_text(
            "دستور سیستم",
            [{"role": "user", "content": "سلام"}],
            max_output_tokens=400,
            timeout=10,
        )

        self.assertEqual(answer, "پاسخ آزمایشی")
        args, kwargs = post.call_args
        self.assertEqual(args[0], "https://www.freeai.com/api/v1/chat/completions")
        self.assertEqual(kwargs["json"]["model"], "auto/coding:free")
        self.assertEqual(kwargs["json"]["max_tokens"], 400)
        self.assertEqual(kwargs["json"]["messages"][0]["role"], "system")
        self.assertEqual(kwargs["json"]["messages"][1]["content"], "سلام")
        self.assertEqual(kwargs["timeout"], 10)

    @patch.dict(os.environ, {"AI_PROVIDER": "freeai"}, clear=True)
    def test_selected_provider_without_key_is_not_configured(self):
        self.assertFalse(ai_provider.is_configured())

    def test_unknown_provider_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "AI_PROVIDER_UNSUPPORTED"):
            ai_provider.get_provider_config({"AI_PROVIDER": "unknown"})


if __name__ == "__main__":
    unittest.main(verbosity=2)
