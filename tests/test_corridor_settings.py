import json
import unittest

from streamlit.testing.v1 import AppTest

from app.corridor_view import _export_settings, _load_settings


class CorridorSettingsTests(unittest.TestCase):
    def test_restore_downloaded_settings_in_a_new_session(self):
        def open_corridor():
            return AppTest.from_string(
                "from app.corridor_view import render_corridor\nrender_corridor()",
                default_timeout=120,
            ).run()

        first = open_corridor()
        self.assertFalse(first.exception, [e.message for e in first.exception])
        first.selectbox(key="corr_scenario").select(2019)
        first.slider(key="corr_crail").set_value(11500.0)
        first.select_slider(key="corr_service_share").set_value(0.5).run()
        self.assertFalse(first.exception, [e.message for e in first.exception])
        self.assertTrue(any(btn.label == "Скачать настройки" for btn in first.get("download_button")))
        raw = _export_settings(first.session_state)

        second = open_corridor()
        self.assertNotEqual(second.selectbox(key="corr_scenario").value, 2019)
        second.file_uploader(key="corr_settings_upload").upload(
            "okno-corridor-settings.json", raw, "application/json",
        ).run()
        second.button(key="corr_settings_restore").click().run()
        self.assertFalse(second.exception, [e.message for e in second.exception])
        self.assertEqual(second.selectbox(key="corr_scenario").value, 2019)
        self.assertEqual(second.slider(key="corr_crail").value, 11500.0)
        self.assertEqual(second.select_slider(key="corr_service_share").value, 0.5)
        self.assertEqual(raw, _export_settings(second.session_state))
        self.assertEqual(
            [metric.value for metric in first.metric],
            [metric.value for metric in second.metric],
        )

        invalid = json.loads(raw)
        invalid["settings"]["corr_rail_cap"] = -1
        second.file_uploader(key="corr_settings_upload").set_value(
            ("invalid.json", json.dumps(invalid).encode(), "application/json")
        ).run()
        second.button(key="corr_settings_restore").click().run()
        self.assertTrue(any("допустимые пределы" in error.value for error in second.error))
        self.assertEqual(raw, _export_settings(second.session_state))

    def test_invalid_format_and_oversized_input(self):
        with self.assertRaisesRegex(ValueError, "корректный JSON"):
            _load_settings(b"?", [2019])
        with self.assertRaisesRegex(ValueError, "слишком большой"):
            _load_settings(b" " * 16385, [2019])
