import os
import json
import unittest
import time
from unittest.mock import Mock, patch

import ai_provider
import bot


class AIProviderTests(unittest.TestCase):
    def test_freeai_uses_chat_completions_base_url_and_model(self):
        env = {
            "AI_PROVIDER": "freeai",
            "FREEAI_API_KEY": "fai_test_token",
            "FREEAI_MODEL": "auto/chat:free",
            "FREEAI_BASE_URL": "https://www.freeai.com/api/v1/",
        }
        config = ai_provider.get_provider_config(env)

        self.assertEqual(config["provider"], "freeai")
        self.assertEqual(config["endpoint"], "https://www.freeai.com/api/v1/chat/completions")
        self.assertEqual(config["model"], "auto/chat:free")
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
        "FREEAI_MODEL": "auto/chat:free",
        "FREEAI_BASE_URL": "https://www.freeai.com/api/v1",
    }, clear=True)
    @patch("ai_provider.requests.post")
    def test_freeai_request_uses_chat_payload(self, post):
        response = Mock()
        response.status_code = 200
        response.iter_lines.return_value = iter([
            'data: {"choices":[{"delta":{"content":"پاسخ آزمایشی"},"finish_reason":null}]}',
            "data: [DONE]",
        ])
        post.return_value = response

        answer = ai_provider.complete_text(
            "دستور سیستم",
            [{"role": "user", "content": "سلام"}],
            max_output_tokens=400,
            timeout=10,
            reasoning_enabled=False,
        )

        self.assertEqual(answer, "پاسخ آزمایشی")
        args, kwargs = post.call_args
        self.assertEqual(args[0], "https://www.freeai.com/api/v1/chat/completions")
        self.assertEqual(kwargs["json"]["model"], "auto/chat:free")
        self.assertEqual(kwargs["json"]["max_tokens"], 400)
        self.assertEqual(kwargs["json"]["reasoning"], {"enabled": False})
        self.assertEqual(kwargs["json"]["stream_options"], {"include_usage": True})
        self.assertEqual(kwargs["json"]["messages"][0]["role"], "system")
        self.assertEqual(kwargs["json"]["messages"][1]["content"], "سلام")
        self.assertEqual(kwargs["timeout"], 10)
        self.assertTrue(kwargs["stream"])
        self.assertTrue(kwargs["json"]["stream"])

    @patch.dict(os.environ, {
        "AI_PROVIDER": "freeai",
        "FREEAI_API_KEY": "fai_test_token",
        "FREEAI_MODEL": "auto/chat:free",
    }, clear=True)
    @patch("ai_provider.requests.post")
    def test_direct_freeai_model_accepts_explicit_no_reasoning_effort(self, post):
        response = Mock()
        response.status_code = 200
        response.iter_lines.return_value = iter([
            'data: {"choices":[{"delta":{"content":"پاسخ کوتاه"},"finish_reason":"stop"}]}',
            "data: [DONE]",
        ])
        post.return_value = response

        answer = ai_provider.complete_text(
            "دستور سیستم",
            [{"role": "user", "content": "خلاصه کن"}],
            model_override="cheaperinference/beam-contributor",
            max_output_tokens=2048,
            freeai_reasoning_effort="none",
        )

        self.assertEqual(answer, "پاسخ کوتاه")
        payload = post.call_args.kwargs["json"]
        self.assertEqual(payload["model"], "cheaperinference/beam-contributor")
        self.assertEqual(payload["reasoning"], {"effort": "none"})
        self.assertNotIn("reasoning_enabled", payload)
        self.assertNotIn("reasoning_effort", payload)

    @patch("bot.get_news_context")
    def test_ai_context_uses_explicit_scores_and_display_precision(self, get_news_context):
        get_news_context.return_value = {
            "fresh": True,
            "bias": "BEARISH",
            "verified_bias": "BEARISH",
            "items": [],
        }
        previous = bot.LATEST_ANALYSIS
        try:
            bot.LATEST_ANALYSIS = {
                "price": 60.39123456,
                "direction": "NO TRADE",
                "technical_direction": "WAIT_VOLUME",
                "base_direction": "WAIT_VOLUME",
                "bias": "LONG",
                "long": 3,
                "short": 2,
                "rsi": 56.92597573547927,
                "volume": False,
                "volume_ratio": 0.764322,
                "vwap": 60.123456,
                "vwap_distance_pct": 0.6075907820225712,
                "vwap_position": "ABOVE",
                "adx_5m": 26.6810038,
                "adx_15m": 32.30593555,
                "oi_change_sol_pct": -0.13841739383490506,
                "cvd_net_delta_pct": -6.839214842634413,
                "signal_confluence": {
                    "status": "NOT_APPLICABLE",
                    "direction": "WAIT_VOLUME",
                    "confluence_index": None,
                    "supporting_groups": [],
                    "opposing_groups": [],
                    "reasons": [],
                    "note": "این شاخص احتمال برد یا تضمین سود نیست.",
                },
            }

            context = bot._build_ai_context()
            latest = context["latest_analysis"]
        finally:
            bot.LATEST_ANALYSIS = previous

        self.assertEqual(latest["long_score"], 3)
        self.assertEqual(latest["short_score"], 2)
        self.assertNotIn("long", latest)
        self.assertNotIn("short", latest)
        self.assertEqual(latest["price"], 60.3912)
        self.assertEqual(latest["rsi_5m"], 56.93)
        self.assertEqual(latest["vwap_distance_pct"], 0.608)
        self.assertEqual(latest["adx_5m"], 26.68)
        self.assertEqual(latest["oi_change_sol_pct"], -0.138)
        self.assertEqual(latest["cvd_net_delta_pct"], -6.839)
        self.assertFalse(latest["volume_confirmed"])
        self.assertEqual(latest["signal_confluence"]["status"], "NOT_APPLICABLE")
        self.assertEqual(latest["signal_confluence"]["reasons"], [])
        self.assertIn("disclaimer", latest["signal_confluence"])
        self.assertNotIn("note", latest["signal_confluence"])

    @patch("bot.get_provider_config")
    @patch("bot.complete_ai_text", return_value="پاسخ آزمایشی")
    def test_freeai_short_question_uses_fast_chat_route(self, complete, get_config):
        get_config.return_value = {
            "provider": "freeai",
            "api_key": "test-token",
            "model": "auto/reasoning:free",
        }

        answer = bot._call_openai_assistant(987654321, "RSI در بازار SOL چه مفهومی دارد؟")

        self.assertEqual(answer, "پاسخ آزمایشی")
        self.assertEqual(
            complete.call_args.kwargs["timeout"],
            bot.FREEAI_CHAT_TIMEOUT_SECONDS,
        )
        self.assertEqual(complete.call_args.kwargs["max_output_tokens"], bot.AI_MAX_OUTPUT_TOKENS)
        self.assertEqual(complete.call_args.kwargs["model_override"], bot.FREEAI_ASSISTANT_FAST_MODEL)
        self.assertEqual(complete.call_args.kwargs["freeai_reasoning_effort"], "none")

    @patch("bot.get_provider_config")
    @patch("bot.complete_ai_text", return_value="پاسخ آزمایشی")
    def test_freeai_deep_analysis_keeps_reasoning_route(self, complete, get_config):
        get_config.return_value = {
            "provider": "freeai",
            "api_key": "test-token",
            "model": "auto/reasoning:free",
        }

        bot._call_openai_assistant(
            987654323,
            "یک تحلیل جامع و چندعاملی SOL با ICT و Order Flow ارائه بده."
        )

        self.assertIsNone(complete.call_args.kwargs["model_override"])
        self.assertEqual(
            complete.call_args.kwargs["timeout"],
            bot.FREEAI_ASSISTANT_TIMEOUT_SECONDS,
        )
        self.assertIsNone(complete.call_args.kwargs["max_output_tokens"])

    @patch("bot.get_provider_config")
    @patch("bot.complete_ai_text", return_value="پاسخ آزمایشی")
    def test_openai_assistant_keeps_existing_timeout(self, complete, get_config):
        get_config.return_value = {
            "provider": "openai",
            "api_key": "test-token",
            "model": "gpt-test",
        }

        bot._call_openai_assistant(987654322, "سلام")

        self.assertEqual(
            complete.call_args.kwargs["timeout"],
            bot.OPENAI_TIMEOUT_SECONDS,
        )
        self.assertEqual(
            complete.call_args.kwargs["max_output_tokens"],
            bot.AI_MAX_OUTPUT_TOKENS,
        )

    @patch.dict(os.environ, {
        "AI_PROVIDER": "freeai",
        "FREEAI_API_KEY": "fai_test_token",
        "FREEAI_MODEL": "auto/chat:free",
    }, clear=True)
    @patch("ai_provider.requests.post")
    def test_truncated_stream_reads_usage_and_logs_selected_model(self, post):
        response = Mock()
        response.status_code = 200
        response.headers = {"x-request-id": "req_test_123"}
        response.iter_lines.return_value = iter([
            'data: {"model":"provider/selected-chat-model","choices":[{"delta":{"content":"متن ناقص"},"finish_reason":"length"}]}'.encode("utf-8"),
            b'data: {"choices":[],"usage":{"prompt_tokens":321,"completion_tokens":2500,"total_tokens":2821,"completion_tokens_details":{"reasoning_tokens":0}}}',
            b"data: [DONE]",
        ])
        post.return_value = response

        with self.assertLogs("ai_provider", level="WARNING") as captured:
            with self.assertRaisesRegex(RuntimeError, "AI_OUTPUT_TRUNCATED"):
                ai_provider.complete_text(
                    "دستور سیستم",
                    [{"role": "user", "content": "وضعیت؟"}],
                    max_output_tokens=2500,
                )

        diagnostic = "\n".join(captured.output)
        self.assertIn("provider/selected-chat-model", diagnostic)
        self.assertIn("requested_max_tokens=2500", diagnostic)
        self.assertIn("prompt_tokens=321", diagnostic)
        self.assertIn("completion_tokens=2500", diagnostic)
        self.assertIn("request_id=req_test_123", diagnostic)
        response.close.assert_called_once()

    @patch.dict(os.environ, {
        "AI_PROVIDER": "freeai",
        "FREEAI_API_KEY": "fai_test_token",
        "FREEAI_MODEL": "auto/chat:free",
    }, clear=True)
    @patch("ai_provider.requests.post")
    def test_freeai_can_use_provider_default_output_budget(self, post):
        response = Mock()
        response.status_code = 200
        response.iter_lines.return_value = iter([
            'data: {"choices":[{"delta":{"content":"پاسخ کامل"},"finish_reason":"stop"}]}',
            "data: [DONE]",
        ])
        post.return_value = response

        answer = ai_provider.complete_text(
            "دستور سیستم",
            [{"role": "user", "content": "سلام"}],
            max_output_tokens=None,
        )

        self.assertEqual(answer, "پاسخ کامل")
        payload = post.call_args.kwargs["json"]
        self.assertNotIn("max_tokens", payload)
        self.assertEqual(payload["stream_options"], {"include_usage": True})

    @patch.dict(os.environ, {
        "AI_PROVIDER": "freeai",
        "FREEAI_API_KEY": "fai_test_token",
        "FREEAI_MODEL": "auto/chat:free",
    }, clear=True)
    @patch("ai_provider.requests.post")
    def test_freeai_stream_decodes_persian_utf8_bytes(self, post):
        response = Mock()
        response.status_code = 200
        response.iter_lines.return_value = iter([
            'data: {"choices":[{"delta":{"content":"وضعیت ورود فعلی SOL مناسب نیست."},"finish_reason":null}]}'.encode("utf-8"),
            b"data: [DONE]",
        ])
        post.return_value = response

        answer = ai_provider.complete_text(
            "دستور سیستم",
            [{"role": "user", "content": "وضعیت؟"}],
        )

        self.assertEqual(answer, "وضعیت ورود فعلی SOL مناسب نیست.")
        response.iter_lines.assert_called_once_with(decode_unicode=False)

    @patch.dict(os.environ, {
        "AI_PROVIDER": "freeai",
        "FREEAI_API_KEY": "fai_test_token",
        "FREEAI_MODEL": "auto/reasoning:free",
    }, clear=True)
    @patch("ai_provider.requests.post")
    def test_reasoning_route_receives_reasoning_effort_and_output_budget(self, post):
        response = Mock()
        response.status_code = 200
        response.iter_lines.return_value = iter([
            'data: {"model":"provider/reasoning-model","choices":[{"delta":{"content":"تحلیل آزمایشی"},"finish_reason":"stop"}]}',
            "data: [DONE]",
        ])
        post.return_value = response

        answer = ai_provider.complete_text(
            "دستور سیستم",
            [{"role": "user", "content": "تحلیل کن"}],
            max_output_tokens=1800,
            reasoning_effort="low",
            timeout=30,
        )

        self.assertEqual(answer, "تحلیل آزمایشی")
        payload = post.call_args.kwargs["json"]
        self.assertEqual(payload["max_tokens"], 1800)
        self.assertEqual(payload["reasoning_effort"], "low")

    @patch.dict(os.environ, {
        "AI_PROVIDER": "freeai",
        "FREEAI_API_KEY": "fai_test_token",
        "FREEAI_MODEL": "auto/reasoning:free",
    }, clear=True)
    @patch("ai_provider.requests.post")
    def test_empty_truncated_reasoning_response_has_specific_error(self, post):
        response = Mock()
        response.status_code = 200
        response.iter_lines.return_value = iter([
            'data: {"model":"provider/reasoning-model","choices":[{"delta":{"content":"متن ناقص"},"finish_reason":"length"}]}',
            "data: [DONE]",
        ])
        post.return_value = response

        with self.assertRaisesRegex(RuntimeError, "AI_OUTPUT_TRUNCATED"):
            ai_provider.complete_text(
                "دستور سیستم",
                [{"role": "user", "content": "تحلیل کن"}],
                max_output_tokens=1800,
            )

    @patch.dict(os.environ, {
        "AI_PROVIDER": "freeai",
        "FREEAI_API_KEY": "fai_test_token",
        "FREEAI_MODEL": "auto/reasoning:free",
    }, clear=True)
    @patch("ai_provider.requests.post")
    def test_model_override_uses_fast_chat_route(self, post):
        response = Mock()
        response.status_code = 200
        response.iter_lines.return_value = iter([
            'data: {"choices":[{"delta":{"reasoning":"internal","content":"پاسخ آشکار"},"finish_reason":null}]}',
            "data: [DONE]",
        ])
        post.return_value = response

        answer = ai_provider.complete_text(
            "دستور سیستم",
            [{"role": "user", "content": "سلام"}],
            model_override="auto/chat:free",
        )

        self.assertEqual(answer, "پاسخ آشکار")
        payload = post.call_args.kwargs["json"]
        self.assertEqual(payload["model"], "auto/chat:free")
        self.assertNotIn("reasoning_effort", payload)
        self.assertTrue(payload["stream"])

    @patch.dict(os.environ, {
        "AI_PROVIDER": "freeai",
        "FREEAI_API_KEY": "fai_test_token",
        "FREEAI_MODEL": "auto/chat:free",
    }, clear=True)
    @patch("ai_provider.requests.post")
    def test_stream_error_event_maps_upstream_timeout(self, post):
        response = Mock()
        response.status_code = 200
        response.iter_lines.return_value = iter([
            'data: {"error":{"code":"upstream_timeout"}}',
        ])
        post.return_value = response

        with self.assertRaisesRegex(RuntimeError, "AI_HTTP_504_upstream_timeout"):
            ai_provider.complete_text(
                "دستور سیستم",
                [{"role": "user", "content": "سلام"}],
            )

    @patch("ai_provider.time.monotonic", side_effect=[0.0, 5.1])
    def test_stream_total_timeout_stops_repeated_heartbeat_waits(self, monotonic):
        response = Mock()
        response.iter_lines.return_value = iter([b": keep-alive"])
        with self.assertRaisesRegex(RuntimeError, "AI_STREAM_TOTAL_TIMEOUT"):
            ai_provider._extract_streamed_chat_completion_text(
                response,
                requested_max_tokens=550,
                max_elapsed_seconds=5.0,
            )
        response.close.assert_called_once()

    def test_chat_completion_parser_does_not_expose_hidden_reasoning(self):
        payload = {
            "choices": [{
                "message": {
                    "content": None,
                    "reasoning": "متن استدلال پنهان",
                },
                "finish_reason": "length",
            }]
        }
        self.assertEqual(ai_provider._extract_chat_completion_text(payload), "")

    def test_chat_completion_parser_supports_refusal_and_top_level_output_text(self):
        self.assertEqual(
            ai_provider._extract_chat_completion_text({"output_text": "پاسخ نهایی"}),
            "پاسخ نهایی",
        )
        self.assertEqual(
            ai_provider._extract_chat_completion_text({
                "choices": [{"message": {"refusal": "نمی‌توانم در این مورد کمک کنم."}}]
            }),
            "نمی‌توانم در این مورد کمک کنم.",
        )

    def test_latest_internal_sol_analysis_does_not_trigger_web_search(self):
        question = "لطفاً آخرین تحلیل SOL را از داده‌های خود ربات بخوان."
        self.assertTrue(bot._is_bot_related_question(question))
        self.assertFalse(bot._user_requests_web_search(question))

    def test_explicit_external_search_and_source_requests_are_detected(self):
        self.assertTrue(bot._user_requests_web_search("در اینترنت جستجو کن"))
        self.assertTrue(bot._user_requests_web_search("لطفاً لینک و منبع را بده"))

    @patch.dict(os.environ, {"AI_PROVIDER": "freeai"}, clear=True)
    def test_selected_provider_without_key_is_not_configured(self):
        self.assertFalse(ai_provider.is_configured())

    def test_ai_reasoning_intent_detection(self):
        self.assertFalse(bot._ai_requires_deep_reasoning("وضعیت فعلی SOL برای ورود چیست؟"))
        self.assertTrue(bot._ai_requires_deep_reasoning("یک تحلیل جامع و چندعاملی SOL بده"))
        self.assertTrue(bot._ai_requires_deep_reasoning("Explain the order flow and market structure"))

    @patch("bot.get_provider_config")
    @patch("bot.complete_ai_text", return_value="پاسخ آزمایشی")
    def test_assistant_prompt_enforces_persian_numeric_and_news_grounding(self, complete, get_config):
        get_config.return_value = {
            "provider": "freeai",
            "api_key": "test-token",
            "model": "auto/reasoning:free",
        }

        bot._call_openai_assistant(987654329, "لطفاً نقش RSI در تحلیل SOL را توضیح بده.")

        instructions = complete.call_args.args[0]
        self.assertIn("فقط فارسی معیار", instructions)
        self.assertIn("long_score و short_score امتیاز تکنیکال", instructions)
        self.assertIn("disclaimer فقط هشدار عمومی است، نه دلیل NOT_APPLICABLE", instructions)
        self.assertIn("هم‌گرایی اصلاً ارزیابی نشده چون نامزد جهت‌دار وجود ندارد", instructions)
        self.assertIn("افزایش OI به‌تنهایی جهت LONG یا SHORT را تعیین یا تأیید نمی‌کند", instructions)
        self.assertIn("می‌تواند به‌عنوان یک گروه کم‌وزن در دروازهٔ نهایی signal_confluence اثر بگذارد", instructions)
        self.assertIn("مقادیر فیلدهایی که به _pct ختم می‌شوند", instructions)
        self.assertIn("مقدار -0.047 نباید به -0.47 تبدیل شود", instructions)
        self.assertIn("اختلاف آن‌ها به‌تنهایی نشانه تقویت یا تضعیف روند", instructions)
        self.assertIn("news_bias را از verified_news_bias جدا نگه دار", instructions)
        self.assertIn("WAIT_VOLUME یعنی شرط حجم هنوز تأیید نشده است", instructions)
        self.assertIn("اگر شواهد کافی نیست", instructions)


    @patch("bot._build_ai_context")
    @patch("bot.complete_ai_text", return_value="پاسخ اختصاصی به سؤال شماست.")
    @patch("bot.get_provider_config")
    def test_market_snapshot_question_reaches_configured_model(
        self, get_config, complete, build_context
    ):
        get_config.return_value = {
            "provider": "freeai",
            "api_key": "test-token",
            "model": "auto/chat:free",
        }
        build_context.return_value = {
            "latest_analysis": {
                "final_direction": "NO TRADE",
                "long_score": 2,
                "short_score": 3,
            },
            "news_items": [],
        }
        question = "آخرین تحلیل SOL را خلاصه کن و فیلترهای ورود تأییدنشده را نام ببر."

        answer = bot._call_openai_assistant(987654330, question)

        self.assertEqual(answer, "پاسخ اختصاصی به سؤال شماست.")
        complete.assert_called_once()
        user_message = complete.call_args.args[1][-1]["content"]
        self.assertIn(question, user_message)
        self.assertIn('"latest_analysis"', user_message)

    @patch("bot._build_ai_context")
    @patch("bot.get_provider_config")
    @patch("bot.complete_ai_text")
    def test_market_snapshot_has_local_fallback_without_provider_key(
        self, complete, get_config, build_context
    ):
        get_config.return_value = {
            "provider": "freeai",
            "api_key": "",
            "model": "auto/chat:free",
        }
        build_context.return_value = {
            "latest_analysis": {
                "price": 60.32,
                "final_direction": "NO TRADE",
                "market_bias": "NEUTRAL",
                "long_score": 2,
                "short_score": 3,
            }
        }

        answer = bot._call_openai_assistant(
            987654331,
            "آخرین تحلیل SOL را خلاصه کن و فیلترهای ورود تأییدنشده را نام ببر.",
        )

        self.assertIn("خلاصهٔ داده‌های ثبت‌شدهٔ ربات", answer)
        self.assertIn("امتیازهای تکنیکال: لانگ ۲، شورت ۳", answer)
        complete.assert_not_called()

    @patch("bot._build_ai_context")
    @patch("bot.get_provider_config")
    @patch("bot.complete_ai_text", side_effect=RuntimeError("AI_STREAM_TOTAL_TIMEOUT"))
    def test_market_snapshot_uses_factual_fallback_after_freeai_total_timeout(
        self, complete, get_config, build_context
    ):
        get_config.return_value = {
            "provider": "freeai",
            "api_key": "test-token",
            "model": "auto/chat:free",
        }
        build_context.return_value = {
            "latest_analysis": {
                "price": 60.32,
                "final_direction": "NO TRADE",
                "market_bias": "NEUTRAL",
                "long_score": 2,
                "short_score": 3,
            }
        }

        answer = bot._call_openai_assistant(
            987654332,
            "آخرین تحلیل SOL را خلاصه کن و فیلترهای ورود تأییدنشده را نام ببر.",
        )

        self.assertIn("خلاصهٔ داده‌های ثبت‌شدهٔ ربات", answer)
        self.assertIn("امتیازهای تکنیکال: لانگ ۲، شورت ۳", answer)
        complete.assert_called_once()

    def test_market_snapshot_intent_is_detected(self):
        self.assertTrue(bot._is_market_snapshot_question(
            "آخرین تحلیل SOL را خلاصه کن و فیلترهای ورود تأییدنشده را نام ببر."
        ))
        self.assertTrue(bot._is_market_snapshot_question("وضعیت فعلی بازار سول چیست؟"))
        self.assertFalse(bot._is_market_snapshot_question("اندیکاتور RSI چیست؟"))
        self.assertFalse(bot._is_market_snapshot_question("آخرین اخبار SOL را خلاصه کن."))

    def test_persian_quality_guard_detects_mixed_and_foreign_scripts(self):
        from ai_response_quality import inspect_persian_output

        bad = "امتیازات lengthy ۲ و short ۳ است؛ available false؛ 單독"
        result = inspect_persian_output(bad)
        self.assertTrue(result["is_corrupted"])
        self.assertTrue(result["foreign_script"])
        self.assertIn("lengthy", result["unexpected_tokens"])

    def test_persian_quality_guard_allows_known_market_codes(self):
        from ai_response_quality import inspect_persian_output

        good = "جهت نهایی NO TRADE است و وضعیت هم‌گرایی NOT_APPLICABLE ثبت شده است."
        self.assertFalse(inspect_persian_output(good)["is_corrupted"])

    @patch("bot._build_ai_context", return_value={"latest_analysis": {"final_direction": "NO TRADE", "short_score": 3}})
    @patch("bot.get_provider_config", return_value={"provider": "freeai", "api_key": "test-token", "model": "auto/chat:free"})
    @patch("bot.complete_ai_text")
    def test_assistant_repairs_mixed_language_output_with_beam(self, complete, get_config, build_context):
        invalid = "با وجود فشار فروش، рынок هنوز mixed است."
        valid = "با وجود فشار فروش، امتیاز شورت هنوز به حد لازم نرسیده است؛ بنابراین ورود انجام نمی‌شود."
        complete.side_effect = [invalid, valid]
        question = "داده‌های فعلی ربات SOL را تحلیل کن؛ چرا هنوز ورود شورت صادر نشده است؟"

        answer = bot._call_openai_assistant(987654341, question)

        self.assertEqual(answer, valid)
        self.assertEqual(complete.call_count, 2)
        self.assertEqual(complete.call_args_list[1].kwargs["model_override"], bot.FREEAI_NEWS_REPAIR_MODEL)
        self.assertEqual(complete.call_args_list[1].kwargs["freeai_reasoning_effort"], "none")
        self.assertEqual(complete.call_args_list[1].kwargs["max_output_tokens"], 4096)
        repair_prompt = complete.call_args_list[1].args[1][-1]["content"]
        self.assertIn(question, repair_prompt)
        self.assertIn("خلاصهٔ فارسیِ داده‌های ثبت‌شدهٔ ربات", repair_prompt)
        self.assertNotIn(invalid, repair_prompt)
        self.assertNotIn("latest_analysis", repair_prompt)
        self.assertNotIn("short_score", repair_prompt)
        self.assertNotIn("long_dmi_15m_ok", repair_prompt)
        self.assertNotIn("news_items", repair_prompt)
        repair_instructions = complete.call_args_list[1].args[0]
        self.assertIn("کلیدهای JSON", repair_instructions)
        self.assertIn("مقدارهای انگلیسی true و false", repair_instructions)

    @patch("bot._build_ai_context", return_value={"latest_analysis": {"final_direction": "NO TRADE"}})
    @patch("bot.get_provider_config", return_value={"provider": "freeai", "api_key": "test-token", "model": "auto/chat:free"})
    @patch("bot.complete_ai_text", side_effect=[
        "بازار هنوز рынок است.",
        RuntimeError("AI_OUTPUT_TRUNCATED"),
    ])
    def test_assistant_uses_local_persian_snapshot_when_beam_repair_is_truncated(self, complete, get_config, build_context):
        answer = bot._call_openai_assistant(
            987654342,
            "وضعیت فعلی ربات SOL را توضیح بده.",
        )

        self.assertIn("خلاصهٔ فارسیِ مستند", answer)
        self.assertIn("خلاصهٔ داده‌های ثبت‌شدهٔ ربات", answer)
        self.assertNotIn("рынок", answer)
        self.assertEqual(complete.call_count, 2)

    def test_market_snapshot_explains_net_oi_change_vs_interval_bias(self):
        from ai_response_quality import format_ai_market_snapshot

        context = {
            "latest_analysis": {
                "final_direction": "NO TRADE",
                "long_score": 3,
                "short_score": 2,
                "min_directional_score": 4,
                "oi_change_sol_pct": -0.006,
                "oi_interval_bias": "MORE_RISING",
                "oi_rising_intervals": 4,
                "oi_falling_intervals": 2,
                "confirmation_available": True,
                "short_oi_ok": False,
                "short_cvd_ok": True,
                "short_confirmation": False,
                "signal_confluence": {"status": "NOT_APPLICABLE", "reasons": []},
            }
        }

        answer = format_ai_market_snapshot(context)

        self.assertIn("نامزد لانگ یا شورت شکل نگرفته", answer)
        self.assertIn("MORE_RISING به‌تنهایی به معنی افزایش خالص OI نیست", answer)
        self.assertIn("بخش تأییدنشده: OI", answer)
        self.assertIn("NOT_APPLICABLE", answer)


    @patch("bot.get_provider_config", return_value={"provider": "freeai", "api_key": "test-token", "model": "auto/chat:free"})
    @patch("bot.complete_ai_text", return_value="من دستیار هوشمند ربات هستم.")
    def test_assistant_introduction_identifies_sol_bot_as_specialty(self, complete, get_config):
        bot._call_openai_assistant(987654343, "خودت را معرفی کن و بگو چه کارهایی می‌توانی انجام بدهی.")

        instructions = complete.call_args.args[0]
        self.assertIn("دستیار هوشمند عمومی با تخصص ویژه در تحلیل فیوچرز SOL", instructions)
        self.assertIn("در ربات تحلیل فیوچرز SOL تعبیه شده‌ای", instructions)
        self.assertIn("به پرسش‌های عمومی و موضوعات دیگر نیز پاسخ می‌دهی", instructions)

    def test_unknown_provider_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "AI_PROVIDER_UNSUPPORTED"):
            ai_provider.get_provider_config({"AI_PROVIDER": "unknown"})


    def test_news_headline_translation_stores_persian_title(self):
        items = [{"id": "story-1", "title": "Coinbase confirms security incident"}]
        with patch("bot.is_ai_configured", return_value=True), \
             patch("bot.complete_ai_text", return_value="کوین‌بیس وقوع یک رخداد امنیتی را تأیید کرد") as complete, \
             patch("bot._news_is_displayable", return_value=True), \
             patch("bot._news_display_rank", return_value=1):
            count = bot._translate_news_headlines(items)

        self.assertEqual(complete.call_args.kwargs["model_override"], bot.FREEAI_NEWS_MODEL)
        self.assertEqual(complete.call_args.kwargs["max_output_tokens"], 1200)
        self.assertIs(complete.call_args.kwargs["reasoning_enabled"], False)
        self.assertNotIn("reasoning_effort", complete.call_args.kwargs)
        sent = complete.call_args.args[1][0]["content"]
        self.assertEqual(sent, "Coinbase confirms security incident")
        self.assertEqual(count, 1)
        self.assertEqual(
            items[0]["title_fa"],
            "کوین‌بیس وقوع یک رخداد امنیتی را تأیید کرد",
        )

    def test_news_ai_report_explicitly_disables_reasoning(self):
        items = [{
            "title": "Solana network update",
            "summary": "The network update reached its next stage.",
            "source_name": "Cointelegraph",
            "source_domain": "cointelegraph.com",
            "url": "https://cointelegraph.com/example",
            "entity": "CRYPTO_MARKET",
            "category": "SECURITY",
            "severity": "HIGH",
            "sentiment": "BEARISH",
            "verification": "SINGLE_SOURCE",
            "relevance": "CRYPTO_SECURITY",
            "source_trust": "PUBLISHER",
            "published_ts": 1798536000,
        }]
        context = {"fresh": True, "healthy_sources": 6, "items": items}
        valid_narrative = (
            "با توجه به گزیده‌های موجود، این رویدادها بیشتر نشان‌دهندهٔ ریسک امنیتی در بخشی "
            "از بازار رمزارز هستند و به‌تنهایی ارتباط مستقیمی با سولانا را ثابت نمی‌کنند. "
            "اثر احتمالی بر SOL می‌تواند از مسیر کاهش اعتماد و افزایش احتیاط معامله‌گران "
            "باشد، اما برای نسبت دادن فشار مشخص به این دارایی شواهد کافی در دست نیست."
        )
        with patch("bot.select_news_items", return_value=items), \
             patch("bot.get_provider_config", return_value={"api_key": "test-key", "provider": "freeai"}), \
             patch("bot.complete_ai_text", return_value=valid_narrative) as complete:
            report = bot._generate_ai_news_report(context)

        self.assertEqual(complete.call_args.kwargs["freeai_reasoning_effort"], "none")
        self.assertEqual(complete.call_args.kwargs["model_override"], bot.FREEAI_NEWS_MODEL)
        self.assertNotIn("reasoning_enabled", complete.call_args.kwargs)
        self.assertEqual(complete.call_args.kwargs["max_output_tokens"], 2048)
        self.assertIn("🧠 برداشت تحلیلی هوشمند", report)
        self.assertIn(valid_narrative, report)
        self.assertIn("cointelegraph.com/example", report)
        self.assertNotIn("Solana network update", report)

    def test_news_ai_report_uses_beam_repair_after_invalid_primary_output(self):
        items = [{
            "title": "Solana network update",
            "summary": "The network update reached its next stage.",
            "source_name": "Cointelegraph",
            "source_domain": "cointelegraph.com",
            "url": "https://cointelegraph.com/example",
            "entity": "CRYPTO_MARKET",
            "category": "SECURITY",
            "severity": "HIGH",
            "sentiment": "BEARISH",
            "verification": "SINGLE_SOURCE",
            "relevance": "CRYPTO_SECURITY",
            "source_trust": "PUBLISHER",
            "published_ts": 1798536000,
        }]
        context = {"fresh": True, "healthy_sources": 6, "items": items}
        invalid_narrative = "بازار ممکن است محتاط شود؛ рынок remains uncertain."
        valid_narrative = (
            "با توجه به گزیده‌های موجود، این رویدادها بیشتر نشان‌دهندهٔ ریسک امنیتی در بخشی "
            "از بازار رمزارز هستند و به‌تنهایی ارتباط مستقیمی با سولانا را ثابت نمی‌کنند. "
            "اثر احتمالی بر SOL می‌تواند از مسیر کاهش اعتماد و افزایش احتیاط معامله‌گران "
            "باشد، اما برای نسبت دادن فشار مشخص به این دارایی شواهد کافی در دست نیست."
        )
        with patch("bot.select_news_items", return_value=items), \
             patch("bot.get_provider_config", return_value={"api_key": "test-key", "provider": "freeai"}), \
             patch("bot.complete_ai_text", side_effect=[invalid_narrative, valid_narrative]) as complete:
            report = bot._generate_ai_news_report(context)

        self.assertEqual(complete.call_count, 2)
        self.assertEqual(complete.call_args_list[0].kwargs["model_override"], bot.FREEAI_NEWS_MODEL)
        self.assertEqual(complete.call_args_list[1].kwargs["model_override"], bot.FREEAI_NEWS_REPAIR_MODEL)
        self.assertEqual(complete.call_args_list[1].kwargs["freeai_reasoning_effort"], "none")
        self.assertEqual(complete.call_args_list[1].kwargs["max_output_tokens"], 2048)
        self.assertIn("🧠 برداشت تحلیلی هوشمند", report)
        self.assertIn(valid_narrative, report)

    def test_news_headlines_are_sent_to_freeai_one_at_a_time(self):
        items = [
            {"id": "story-a", "title": "Bitcoin market rises"},
            {"id": "story-b", "title": "Solana network upgrade"},
        ]
        replies = ["بازار بیت‌کوین رشد کرد", "ارتقای شبکه سولانا"]
        with patch("bot.is_ai_configured", return_value=True), patch("bot.complete_ai_text", side_effect=replies) as complete, patch("bot._news_is_displayable", return_value=True), patch("bot._news_display_rank", side_effect=lambda item: 2 if item["id"] == "story-a" else 1):
            count = bot._translate_news_headlines(items, max_items=2)

        self.assertEqual(count, 2)
        self.assertEqual(complete.call_count, 2)
        for call in complete.call_args_list:
            self.assertIsInstance(call.args[1][0]["content"], str)
        self.assertEqual(items[0]["title_fa"], "بازار بیت‌کوین رشد کرد")
        self.assertEqual(items[1]["title_fa"], "ارتقای شبکه سولانا")

    def test_bad_headline_does_not_prevent_next_headline_translation(self):
        items = [
            {"id": "story-bad", "title": "Company report"},
            {"id": "story-good", "title": "Solana network upgrade"},
        ]
        replies = [
            "گزارش شرکت slowed",
            "گزارش شرکت slowed",
            "ارتقای شبکه سولانا",
        ]
        with patch("bot.is_ai_configured", return_value=True), patch("bot.complete_ai_text", side_effect=replies) as complete, patch("bot._news_is_displayable", return_value=True), patch("bot._news_display_rank", return_value=1):
            count = bot._translate_news_headlines(items, max_items=2)

        self.assertEqual(count, 1)
        self.assertNotIn("title_fa", items[0])
        self.assertEqual(items[0]["title_fa_rejected_version"], bot.NEWS_HEADLINE_VALIDATION_VERSION)
        self.assertEqual(complete.call_args_list[1].kwargs["model_override"], bot.FREEAI_NEWS_REPAIR_MODEL)
        self.assertEqual(items[1]["title_fa"], "ارتقای شبکه سولانا")

    def test_news_deduplicate_preserves_rejected_state_for_same_article(self):
        fresh = {
            "id": "same-story",
            "title": "Solana network outage reported",
            "entity": "SOLANA",
            "category": "NETWORK",
            "published_ts": 1000,
            "source_domain": "publisher.example",
            "source_name": "Publisher",
            "source_trust": "PUBLISHER",
        }
        cached = {
            **fresh,
            "title_fa_rejected": True,
            "title_fa_rejected_version": 5,
        }

        with patch("bot._news_domain_matches", return_value=False):
            merged = bot._news_deduplicate([fresh, cached])

        self.assertEqual(len(merged), 1)
        self.assertTrue(merged[0]["title_fa_rejected"])
        self.assertEqual(merged[0]["title_fa_rejected_version"], 5)

    def test_news_deduplicate_preserves_persian_translation_for_same_article(self):
        fresh = {
            "id": "same-story",
            "title": "Solana network upgrade completed",
            "entity": "SOLANA",
            "category": "NETWORK",
            "published_ts": 1000,
            "source_domain": "publisher.example",
            "source_name": "Publisher",
            "source_trust": "PUBLISHER",
        }
        cached = {
            **fresh,
            "title_fa": "ارتقای شبکه سولانا تکمیل شد",
        }

        with patch("bot._news_domain_matches", return_value=False):
            merged = bot._news_deduplicate([fresh, cached])

        self.assertEqual(len(merged), 1)
        self.assertEqual(merged[0]["title_fa"], "ارتقای شبکه سولانا تکمیل شد")
        self.assertNotIn("title_fa_rejected", merged[0])

    def test_previously_rejected_headlines_do_not_block_later_candidates(self):
        items = [
            {
                "id": f"rejected-{index}",
                "title": f"Previously rejected headline {index}",
                "title_fa_rejected": True,
                "title_fa_rejected_version": 10,
            }
            for index in range(5)
        ]
        items.append({
            "id": "new-headline",
            "title": "Solana network upgrade",
        })

        with patch("bot.is_ai_configured", return_value=True), \
             patch("bot.complete_ai_text", return_value="ارتقای شبکه سولانا") as complete, \
             patch("bot._news_is_displayable", return_value=True), \
             patch("bot._news_display_rank", return_value=1):
            count = bot._translate_news_headlines(items, max_items=1)

        self.assertEqual(count, 1)
        self.assertEqual(complete.call_count, 1)
        self.assertEqual(items[-1]["title_fa"], "ارتقای شبکه سولانا")

    def test_stale_rejected_headlines_are_retried_after_fresh_candidates(self):
        item = {
            "id": "stale-rejected",
            "title": "Coinbase confirms security incident",
            "title_fa_rejected": True,
            "title_fa_rejected_version": 10,
        }
        replies = ["کوین‌بیس وقوع یک رخداد امنیتی را تأیید کرد"]
        with patch("bot.is_ai_configured", return_value=True), \
             patch("bot.complete_ai_text", side_effect=replies) as complete, \
             patch("bot._news_is_displayable", return_value=True), \
             patch("bot._news_display_rank", return_value=1):
            count = bot._translate_news_headlines([item], max_items=1)

        self.assertEqual(count, 1)
        self.assertEqual(complete.call_count, 1)
        self.assertEqual(item["title_fa"], "کوین‌بیس وقوع یک رخداد امنیتی را تأیید کرد")

    def test_cached_old_rejection_survives_dedup_and_is_retried_after_upgrade(self):
        fresh = {
            "id": "same-headline",
            "title": "Coinbase confirms security incident",
            "entity": "CRYPTO_MARKET",
            "category": "SECURITY",
            "severity": "HIGH",
            "source_domain": "coindesk.com",
            "source_name": "CoinDesk",
            "source_trust": "PUBLISHER",
            "published_ts": 1000,
        }
        cached = {
            **fresh,
            "title_fa_rejected": True,
            "title_fa_rejected_version": bot.NEWS_HEADLINE_VALIDATION_VERSION - 1,
            "title_fa_rejected_reason": "latin_fragments",
        }
        with patch("bot._news_domain_matches", return_value=False):
            merged = bot._news_deduplicate([fresh, cached])

        self.assertEqual(len(merged), 1)
        self.assertEqual(
            merged[0]["title_fa_rejected_version"],
            bot.NEWS_HEADLINE_VALIDATION_VERSION - 1,
        )
        with patch("bot.is_ai_configured", return_value=True), \
             patch("bot.complete_ai_text", return_value="کوین‌بیس وقوع یک رخداد امنیتی را تأیید کرد") as complete, \
             patch("bot._news_is_displayable", return_value=True), \
             patch("bot._news_display_rank", return_value=1):
            count = bot._translate_news_headlines(merged, max_items=1)

        self.assertEqual(count, 1)
        self.assertEqual(complete.call_count, 1)
        self.assertEqual(merged[0]["title_fa"], "کوین‌بیس وقوع یک رخداد امنیتی را تأیید کرد")

    def test_expired_provider_cooldown_allows_translation_retry(self):
        item = {
            "id": "expired-cooldown",
            "title": "Coinbase confirms security incident",
            "title_fa_rejected": True,
            "title_fa_rejected_reason": "temporary_provider_failure",
            "title_fa_retry_after_ts": time.time() - 1,
            "title_fa_last_error": "TimeoutError",
        }
        with patch("bot.is_ai_configured", return_value=True), \
             patch("bot.complete_ai_text", return_value="کوین‌بیس وقوع یک رخداد امنیتی را تأیید کرد") as complete, \
             patch("bot._news_is_displayable", return_value=True), \
             patch("bot._news_display_rank", return_value=1):
            count = bot._translate_news_headlines([item], max_items=1)

        self.assertEqual(count, 1)
        self.assertEqual(complete.call_count, 1)
        self.assertNotIn("title_fa_retry_after_ts", item)
        self.assertNotIn("title_fa_last_error", item)

    def test_headline_rejected_by_previous_version_is_requeued_after_validator_upgrade(self):
        old_version = bot.NEWS_HEADLINE_VALIDATION_VERSION - 1
        item = {
            "id": "previously-rejected-v11",
            "title": "Coinbase confirms security incident",
            "title_fa_rejected": True,
            "title_fa_rejected_version": old_version,
        }
        with patch("bot.is_ai_configured", return_value=True), \
             patch("bot.complete_ai_text", return_value="کوین‌بیس وقوع یک رخداد امنیتی را تأیید کرد") as complete, \
             patch("bot._news_is_displayable", return_value=True), \
             patch("bot._news_display_rank", return_value=1):
            count = bot._translate_news_headlines([item], max_items=1)

        self.assertEqual(count, 1)
        self.assertEqual(complete.call_count, 1)
        self.assertEqual(
            item["title_fa_translation_version"],
            bot.NEWS_HEADLINE_VALIDATION_VERSION,
        )
        self.assertNotIn("title_fa_rejected", item)

    def test_transient_translation_provider_error_uses_cooldown_not_permanent_rejection(self):
        item = {"id": "temporary-failure", "title": "Coinbase confirms security incident"}
        with patch("bot.is_ai_configured", return_value=True), \
             patch("bot.complete_ai_text", side_effect=TimeoutError("temporary timeout")) as complete, \
             patch("bot._news_is_displayable", return_value=True), \
             patch("bot._news_display_rank", return_value=1):
            count = bot._translate_news_headlines([item], max_items=1)

        self.assertEqual(count, 0)
        self.assertEqual(complete.call_count, 1)
        self.assertTrue(item["title_fa_rejected"])
        self.assertNotIn("title_fa_rejected_version", item)
        self.assertEqual(
            item["title_fa_rejected_reason"],
            "temporary_provider_failure",
        )
        self.assertGreater(
            item["title_fa_retry_after_ts"],
            time.time(),
        )
        with patch("bot.is_ai_configured", return_value=True), \
             patch("bot.complete_ai_text") as retry, \
             patch("bot._news_is_displayable", return_value=True), \
             patch("bot._news_display_rank", return_value=1):
            second_count = bot._translate_news_headlines([item], max_items=1)

        self.assertEqual(second_count, 0)
        retry.assert_not_called()

    def test_translation_queue_logs_when_all_displayable_headlines_are_currently_rejected(self):
        items = [{
            "id": f"rejected-{index}",
            "title": f"Coinbase confirms security incident {index}",
            "title_fa_rejected": True,
            "title_fa_rejected_version": bot.NEWS_HEADLINE_VALIDATION_VERSION,
        } for index in range(3)]
        with patch("bot.is_ai_configured", return_value=True), \
             patch("bot.complete_ai_text") as complete, \
             patch("bot._news_is_displayable", return_value=True), \
             patch("bot._news_display_rank", return_value=1), \
             self.assertLogs("sol_futures_bot", level="INFO") as captured:
            count = bot._translate_news_headlines(items)

        self.assertEqual(count, 0)
        complete.assert_not_called()
        self.assertTrue(any("rejected_current=3" in line for line in captured.output))
        self.assertTrue(any("selected=0" in line for line in captured.output))

    def test_semantically_wrong_persian_headline_triggers_beam_repair(self):
        source = (
            "Who are Lazarus Group and TraderTraitor? Inside North Korea's hacking groups"
        )
        items = [{
            "id": "story-semantic-repair",
            "title": source,
            "title_fa": "گروه‌های سخت‌افزاری اوکوران و ترادرتایرات در کره شمالی",
            "title_fa_translation_version": 10,
        }]
        repaired = "گروه لازاروس و تریدر تریتور؛ نگاهی به گروه‌های هکری کره شمالی"
        replies = [
            "گروه‌های سخت‌افزاری اوکوران و ترادرتایرات در کره شمالی",
            repaired,
        ]
        with patch("bot.is_ai_configured", return_value=True), \
             patch("bot.complete_ai_text", side_effect=replies) as complete, \
             patch("bot._news_is_displayable", return_value=True), \
             patch("bot._news_display_rank", return_value=1):
            count = bot._translate_news_headlines(items)

        self.assertEqual(count, 1)
        self.assertEqual(complete.call_count, 2)
        self.assertEqual(
            complete.call_args_list[1].kwargs["model_override"],
            bot.FREEAI_NEWS_REPAIR_MODEL,
        )
        self.assertEqual(items[0]["title_fa"], repaired)
        self.assertEqual(
            items[0]["title_fa_translation_version"],
            bot.NEWS_HEADLINE_VALIDATION_VERSION,
        )

    def test_news_headline_retry_repairs_latin_fragments(self):
        items = [{"id": "story-repair", "title": "Coinbase confirms security incident"}]
        replies = [
            "کوین‌بیس رخداد امنیتی را Coinbase تأیید کرد",
            "کوین‌بیس وقوع یک رخداد امنیتی را تأیید کرد",
        ]
        with patch("bot.is_ai_configured", return_value=True), \
             patch("bot.complete_ai_text", side_effect=replies) as complete, \
             patch("bot._news_is_displayable", return_value=True), \
             patch("bot._news_display_rank", return_value=1):
            count = bot._translate_news_headlines(items)

        self.assertEqual(count, 1)
        self.assertEqual(complete.call_count, 2)
        self.assertEqual(items[0]["title_fa"], "کوین‌بیس وقوع یک رخداد امنیتی را تأیید کرد")

    def test_news_headline_rejected_by_previous_validator_is_retried(self):
        items = [{
            "id": "story-old-rejection",
            "title": "Coinbase confirms security incident",
            "title_fa_rejected": True,
            "title_fa_rejected_version": 7,
        }]
        with patch("bot.is_ai_configured", return_value=True), \
             patch("bot.complete_ai_text", return_value="کوین‌بیس وقوع یک رخداد امنیتی را تأیید کرد"), \
             patch("bot._news_is_displayable", return_value=True), \
             patch("bot._news_display_rank", return_value=1):
            count = bot._translate_news_headlines(items)

        self.assertEqual(count, 1)
        self.assertIn("title_fa", items[0])
        self.assertNotIn("title_fa_rejected", items[0])
        self.assertNotIn("title_fa_rejected_version", items[0])

    def test_news_headline_translation_rejects_mixed_language_output(self):
        items = [{"id": "story-mixed", "title": "Coinbase confirms a security incident"}]
        mixed = "کوین‌بیس مورد حمله قرار گرفت - Yahoo_fn"
        with patch("bot.is_ai_configured", return_value=True), \
             patch("bot.complete_ai_text", side_effect=[mixed, mixed]) as complete, \
             patch("bot._news_is_displayable", return_value=True), \
             patch("bot._news_display_rank", return_value=1):
            count = bot._translate_news_headlines(items)
            second_count = bot._translate_news_headlines(items)

        self.assertEqual(count, 0)
        self.assertEqual(second_count, 0)
        self.assertNotIn("title_fa", items[0])
        self.assertTrue(items[0]["title_fa_rejected"])
        self.assertEqual(items[0]["title_fa_rejected_version"], bot.NEWS_HEADLINE_VALIDATION_VERSION)
        self.assertEqual(complete.call_count, 2)

    def test_market_report_hides_mixed_language_cached_headline(self):
        context = {
            "fresh": True,
            "items": [{
                "title": "Coinbase confirms a security incident",
                "title_fa": "کوین‌بیس مورد حمله قرار گرفت - Yahoo_fn",
            }],
        }
        with patch("bot._news_is_displayable", return_value=True), \
             patch("bot._news_display_rank", return_value=1):
            message = bot.format_news_context(context, max_items=3)

        self.assertIn("ترجمهٔ فارسی تیتر خبرها فعلاً در دسترس نیست", message)
        self.assertNotIn("Yahoo_fn", message)
        self.assertNotIn("کوین‌بیس مورد حمله قرار گرفت", message)

    def test_persian_headline_validator_rejects_foreign_scripts(self):
        self.assertFalse(bot._news_is_valid_persian_headline("بازار رمزارز در حال بررسی است؛ рынок"))

    def test_persian_headline_validator_rejects_foreign_scripts(self):
        self.assertFalse(bot._news_is_valid_persian_headline("بازار رمزارز در حال بررسی است؛ рынок"))

    def test_persian_headline_validator_allows_only_asset_tickers_in_latin(self):
        self.assertTrue(bot._news_is_valid_persian_headline("افزایش قیمت SOL در بازار رمزارز"))
        self.assertFalse(bot._news_is_valid_persian_headline("کوین‌بیس مورد حمله قرار گرفت - Yahoo_fn"))
        self.assertFalse(bot._news_is_valid_persian_headline("هکرها فایل‌های kernelstwo را سرقت کردند"))

    def test_market_report_news_section_shows_only_persian_headlines(self):
        context = {
            "fresh": True,
            "items": [
                {
                    "title": "Coinbase confirms security incident",
                    "title_fa": "کوین‌بیس وقوع یک رخداد امنیتی را تأیید کرد",
                    "summary": "English RSS excerpt must not be shown",
                }
            ],
        }
        with patch("bot._news_is_displayable", return_value=True), \
             patch("bot._news_display_rank", return_value=1):
            message = bot.format_news_context(context, max_items=3)

        self.assertIn("کوین‌بیس وقوع یک رخداد امنیتی را تأیید کرد", message)
        self.assertNotIn("Coinbase confirms", message)
        self.assertNotIn("English RSS excerpt", message)
        self.assertEqual(len([line for line in message.splitlines() if line.strip()]), 1)

    def test_market_report_never_falls_back_to_english_headline(self):
        context = {
            "fresh": True,
            "items": [{"title": "Untranslated English headline", "summary": "English summary"}],
        }
        with patch("bot._news_is_displayable", return_value=True), \
             patch("bot._news_display_rank", return_value=1):
            message = bot.format_news_context(context, max_items=3)

        self.assertIn("ترجمهٔ فارسی تیتر خبرها فعلاً در دسترس نیست", message)
        self.assertNotIn("Untranslated English headline", message)
        self.assertNotIn("English summary", message)



    def test_persian_bitcoin_question_is_bot_related_and_uses_market_snapshot_context(self):
        question = "وضعیت فعلی بازار بیت کوین چطور است؟"
        self.assertTrue(bot._is_bot_related_question(question))
        self.assertTrue(bot._is_market_snapshot_question(question))

    def test_persian_bitcoin_now_price_question_is_snapshot_intent(self):
        question = "قیمت بیت‌کوین الان چقدر است؟"
        self.assertTrue(bot._is_bot_related_question(question))
        self.assertTrue(bot._is_market_snapshot_question(question))

if __name__ == "__main__":
    unittest.main(verbosity=2)
