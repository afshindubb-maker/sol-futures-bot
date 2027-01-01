import csv
import os
import tempfile
import unittest
from datetime import datetime, timedelta, timezone

from shadow_experiments import (
    analyze_shadow_variants,
    build_shadow_experiment_report,
    group_shadow_waves,
    group_directional_confirmation_episodes,
)


def make_row(minutes, **overrides):
    stamp = datetime(2026, 12, 1, tzinfo=timezone.utc) + timedelta(
        minutes=minutes
    )
    row = {
        "sample_id": f"sample-{minutes}",
        "candle_close_time_utc": stamp.isoformat(),
        "direction": "LONG",
        "long_score": "4",
        "short_score": "1",
        "volume_ok": "TRUE",
        "volume_ratio": "1.30",
        "vwap_position": "ABOVE",
        "adx_5m": "20",
        "adx_15m": "20",
        "long_dmi_ok": "TRUE",
        "short_dmi_ok": "FALSE",
        "confirmation_available": "TRUE",
        "long_confirmation": "TRUE",
        "short_confirmation": "FALSE",
        "estimated_round_trip_cost_pct": "0.10",
        "entry_gate_blocker": "نامشخص",
        "return_15m_pct": "0.30",
        "outcome_15m": "POSITIVE",
        "return_15m_net_pct": "",
        "return_30m_pct": "0.20",
        "outcome_30m": "POSITIVE",
        "return_30m_net_pct": "",
        "return_60m_pct": "0.10",
        "outcome_60m": "POSITIVE",
        "return_60m_net_pct": "",
    }
    row.update(overrides)
    return row


class ShadowExperimentTests(unittest.TestCase):
    def setUp(self):
        self.rows = [
            make_row(0, entry_gate_blocker="حجم تأیید نشده"),
            make_row(15, long_score="3", entry_gate_blocker="امتیاز ناکافی"),
            make_row(
                30,
                volume_ok="FALSE",
                volume_ratio="1.05",
                entry_gate_blocker="حجم تأیید نشده",
            ),
            make_row(
                45,
                adx_5m="16",
                adx_15m="16",
                entry_gate_blocker="قدرت ADX کافی نیست",
            ),
            make_row(
                60,
                long_score="3",
                volume_ok="FALSE",
                volume_ratio="1.05",
                adx_5m="15",
                adx_15m="15",
                entry_gate_blocker="امتیاز ناکافی",
                return_15m_pct="-0.20",
                outcome_15m="NEGATIVE",
                return_30m_pct="-0.20",
                outcome_30m="NEGATIVE",
                return_60m_pct="-0.20",
                outcome_60m="NEGATIVE",
            ),
            # Same direction and only five minutes later: same wave.
            # Its extreme return must not replace the first wave member.
            make_row(
                65,
                long_score="5",
                volume_ok="TRUE",
                volume_ratio="2.00",
                adx_5m="30",
                adx_15m="30",
                entry_gate_blocker="حجم تأیید نشده",
                return_15m_pct="50",
                outcome_15m="POSITIVE",
            ),
        ]

    def test_opposite_direction_does_not_split_same_direction_wave(self):
        rows = [
            make_row(0, sample_id="long-0", direction="LONG"),
            make_row(
                5,
                sample_id="short-5",
                direction="SHORT",
                long_score="1",
                short_score="4",
                vwap_position="BELOW",
                long_dmi_ok="FALSE",
                short_dmi_ok="TRUE",
                long_confirmation="FALSE",
                short_confirmation="TRUE",
            ),
            make_row(10, sample_id="long-10", direction="LONG"),
            make_row(
                15,
                sample_id="short-15",
                direction="SHORT",
                long_score="1",
                short_score="4",
                vwap_position="BELOW",
                long_dmi_ok="FALSE",
                short_dmi_ok="TRUE",
                long_confirmation="FALSE",
                short_confirmation="TRUE",
            ),
            make_row(20, sample_id="long-20", direction="LONG"),
        ]

        groups = group_shadow_waves(rows)
        self.assertEqual(len(groups), 2)
        by_direction = {
            group[0]["direction"]: [row["sample_id"] for row in group]
            for group in groups
        }
        self.assertEqual(
            by_direction["LONG"], ["long-0", "long-10", "long-20"]
        )
        self.assertEqual(
            by_direction["SHORT"], ["short-5", "short-15"]
        )
        self.assertEqual(analyze_shadow_variants(rows)["independent_waves"], 2)

    def test_dmi_cvd_confirmation_episodes_split_when_either_check_fails(self):
        rows = [
            make_row(0, sample_id="confirmed-0", long_dmi_ok="TRUE", long_cvd_ok="TRUE"),
            make_row(5, sample_id="cvd-lost", long_dmi_ok="TRUE", long_cvd_ok="FALSE"),
            make_row(10, sample_id="confirmed-10", long_dmi_ok="TRUE", long_cvd_ok="TRUE"),
            make_row(15, sample_id="dmi-lost", long_dmi_ok="FALSE", long_cvd_ok="TRUE"),
            make_row(20, sample_id="confirmed-20", long_dmi_ok="TRUE", long_cvd_ok="TRUE"),
        ]

        episodes = group_directional_confirmation_episodes(rows)

        self.assertEqual(
            [[row["sample_id"] for row in episode] for episode in episodes],
            [["confirmed-0"], ["confirmed-10"], ["confirmed-20"]],
        )

    def test_opposite_direction_does_not_split_confirmation_episode(self):
        rows = [
            make_row(0, sample_id="long-0", direction="LONG",
                     long_dmi_ok="TRUE", long_cvd_ok="TRUE"),
            make_row(5, sample_id="short-5", direction="SHORT",
                     long_dmi_ok="FALSE", long_cvd_ok="FALSE",
                     short_dmi_ok="TRUE", short_cvd_ok="TRUE"),
            make_row(10, sample_id="long-10", direction="LONG",
                     long_dmi_ok="TRUE", long_cvd_ok="TRUE"),
        ]

        episodes = group_directional_confirmation_episodes(
            rows, max_gap_seconds=10 * 60
        )

        by_direction = {
            episode[0]["direction"]: [row["sample_id"] for row in episode]
            for episode in episodes
        }
        self.assertEqual(by_direction["LONG"], ["long-0", "long-10"])
        self.assertEqual(by_direction["SHORT"], ["short-5"])

    def test_missing_five_minute_sample_splits_confirmation_episode(self):
        rows = [
            make_row(0, sample_id="confirmed-0",
                     long_dmi_ok="TRUE", long_cvd_ok="TRUE"),
            make_row(10, sample_id="confirmed-10",
                     long_dmi_ok="TRUE", long_cvd_ok="TRUE"),
        ]

        episodes = group_directional_confirmation_episodes(rows)

        self.assertEqual(
            [[row["sample_id"] for row in episode] for episode in episodes],
            [["confirmed-0"], ["confirmed-10"]],
        )

    def test_sample_csv_confirmation_pattern_forms_four_diagnostic_episodes(self):
        confirmation = [
            False, False, True, True, False, True, False,
            True, False, False, False, False, True, True,
        ]
        rows = [
            make_row(
                index * 5,
                sample_id=f"btc-{index}",
                direction="LONG",
                long_dmi_ok="TRUE",
                long_cvd_ok="TRUE" if confirmed else "FALSE",
            )
            for index, confirmed in enumerate(confirmation)
        ]

        episodes = group_directional_confirmation_episodes(rows)

        self.assertEqual(len(episodes), 4)
        self.assertEqual(sum(len(episode) for episode in episodes), 6)
        self.assertEqual(
            [[row["sample_id"] for row in episode] for episode in episodes],
            [
                ["btc-2", "btc-3"],
                ["btc-5"],
                ["btc-7"],
                ["btc-12", "btc-13"],
            ],
        )

    def test_variants_relax_only_the_selected_gate(self):
        result = analyze_shadow_variants(self.rows)
        self.assertEqual(result["raw_rows"], 6)
        self.assertEqual(result["independent_waves"], 5)

        by_key = {item["key"]: item for item in result["variants"]}
        self.assertEqual(by_key["current"]["passed_waves"], 1)
        self.assertEqual(by_key["score_3"]["passed_waves"], 2)
        self.assertEqual(by_key["volume_1_0"]["passed_waves"], 2)
        self.assertEqual(by_key["adx_15"]["passed_waves"], 2)
        self.assertEqual(by_key["combined"]["passed_waves"], 5)

    def test_returns_use_net_cost_and_only_wave_anchors(self):
        result = analyze_shadow_variants(self.rows)
        combined = next(
            item for item in result["variants"] if item["key"] == "combined"
        )
        stats = combined["horizons"]["15m"]
        self.assertEqual(stats["completed"], 5)
        self.assertEqual(stats["positive"], 4)
        self.assertEqual(stats["negative"], 1)
        self.assertAlmostEqual(stats["average_net_pct"], 0.10, places=6)

    def test_blocker_breakdown_uses_only_wave_anchors_and_net_returns(self):
        result = analyze_shadow_variants(self.rows)
        by_blocker = {
            item["blocker"]: item for item in result["blocker_breakdown"]
        }

        volume = by_blocker["حجم تأیید نشده"]
        self.assertEqual(volume["waves"], 2)
        self.assertEqual(volume["directions"]["long"], 2)
        volume_15m = volume["horizons"]["15m"]
        self.assertEqual(volume_15m["completed"], 2)
        self.assertEqual(volume_15m["positive"], 2)
        self.assertEqual(volume_15m["negative"], 0)
        self.assertAlmostEqual(volume_15m["average_net_pct"], 0.20, places=6)

        score = by_blocker["امتیاز ناکافی"]
        self.assertEqual(score["waves"], 2)
        score_15m = score["horizons"]["15m"]
        self.assertEqual(score_15m["completed"], 2)
        self.assertEqual(score_15m["positive"], 1)
        self.assertEqual(score_15m["negative"], 1)
        self.assertAlmostEqual(score_15m["average_net_pct"], -0.05, places=6)

    def test_blocker_results_are_split_by_direction(self):
        rows = [
            make_row(
                0,
                direction="LONG",
                entry_gate_blocker="امتیاز ناکافی",
                return_15m_pct="0.30",
                outcome_15m="POSITIVE",
            ),
            make_row(
                20,
                direction="SHORT",
                long_score="1",
                short_score="4",
                short_dmi_ok="TRUE",
                vwap_position="BELOW",
                short_confirmation="TRUE",
                entry_gate_blocker="امتیاز ناکافی",
                return_15m_pct="-0.30",
                outcome_15m="NEGATIVE",
            ),
        ]
        result = analyze_shadow_variants(rows)
        blocker = result["blocker_breakdown"][0]

        self.assertEqual(blocker["waves"], 2)
        self.assertEqual(blocker["directions"], {"long": 1, "short": 1})
        self.assertEqual(blocker["by_direction"]["LONG"]["waves"], 1)
        self.assertEqual(blocker["by_direction"]["SHORT"]["waves"], 1)
        self.assertAlmostEqual(
            blocker["by_direction"]["LONG"]["horizons"]["15m"]["average_net_pct"],
            0.20,
            places=6,
        )
        self.assertAlmostEqual(
            blocker["by_direction"]["SHORT"]["horizons"]["15m"]["average_net_pct"],
            -0.40,
            places=6,
        )

    def test_legacy_rows_without_wave_columns_are_supported(self):
        result = analyze_shadow_variants([make_row(0)])
        self.assertEqual(result["independent_waves"], 1)
        self.assertEqual(
            next(
                item["passed_waves"]
                for item in result["variants"]
                if item["key"] == "current"
            ),
            1,
        )

    def test_report_reads_csv_and_states_research_limitations(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "shadow_testing.csv")
            with open(path, "w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(
                    handle, fieldnames=list(self.rows[0].keys())
                )
                writer.writeheader()
                writer.writerows(self.rows)

            report = build_shadow_experiment_report(path)
        self.assertIn("خوشهٔ موجی: 5", report)
        self.assertIn("عملکرد خوشه‌های موجی بر اساس علت رد موتور اصلی", report)
        self.assertIn("حجم تأیید نشده", report)
        self.assertIn("↳ لانگ", report)
        self.assertIn("نمایندهٔ تمام وضعیت‌های بازار نیست", report)
        self.assertIn("هیچ فیلتر اصلی تغییر نکرده", report)

    def test_missing_file_returns_explanation(self):
        with tempfile.TemporaryDirectory() as directory:
            report = build_shadow_experiment_report(
                os.path.join(directory, "missing.csv")
            )
        self.assertIn("هنوز فایل Shadow", report)


if __name__ == "__main__":
    unittest.main(verbosity=2)
