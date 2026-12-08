import io
import logging
import unittest
from pathlib import Path
from unittest import mock

import requests
from PIL import Image

logging.disable(logging.CRITICAL)
import app
logging.disable(logging.NOTSET)


class StubResponse:
    def __init__(self, payload, status_code=200):
        self.payload = payload
        self.status_code = status_code

    def json(self):
        return self.payload

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"HTTP {self.status_code}")


def png_bytes(size=(32, 24)):
    image = Image.new("RGB", size, (160, 70, 90))
    buffer = io.BytesIO()
    image.save(buffer, "PNG")
    return buffer.getvalue()


class EmergencyTextTests(unittest.TestCase):
    def test_severe_breathlessness_is_detected(self):
        self.assertTrue(app.reports_severe_breathlessness("Ich habe starke Atemnot"))
        self.assertTrue(app.reports_severe_breathlessness("Ich bekomme keine Luft"))
        self.assertTrue(app.reports_severe_breathlessness("kaum Luft"))

    def test_denial_and_unrelated_symptoms_do_not_trigger(self):
        self.assertFalse(app.reports_severe_breathlessness("Ich habe keine starke Atemnot"))
        self.assertFalse(app.reports_severe_breathlessness("Juckreiz seit zwei Tagen"))
        self.assertFalse(app.reports_severe_breathlessness(""))


class ImageInputTests(unittest.TestCase):
    def test_valid_image_is_normalized_to_small_rgb_jpeg(self):
        preview, payload = app.prepare_image(png_bytes())
        self.assertEqual(preview.mode, "RGB")
        self.assertEqual(preview.size, (32, 24))
        with Image.open(io.BytesIO(payload)) as processed:
            self.assertEqual(processed.format, "JPEG")

    def test_invalid_image_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "nicht als Bild geöffnet"):
            app.prepare_image(b"this is not an image")

    def test_decompression_bomb_is_rejected(self):
        with mock.patch.object(app.Image, "open", side_effect=Image.DecompressionBombError("too many pixels")):
            with self.assertRaisesRegex(ValueError, "nicht als Bild geöffnet"):
                app.prepare_image(b"image header")

    def test_file_over_12mb_is_rejected_before_decode(self):
        with self.assertRaisesRegex(ValueError, "höchstens 12 MB"):
            app.prepare_image(b"x" * (app.MAX_IMAGE_BYTES + 1))

    def test_excessive_pixel_dimensions_are_rejected_before_decode(self):
        candidate = mock.MagicMock()
        candidate.__enter__.return_value = candidate
        candidate.width = 8000
        candidate.height = 6000
        with mock.patch.object(app.Image, "open", return_value=candidate) as open_image:
            with self.assertRaisesRegex(ValueError, "zu hohe Auflösung"):
                app.prepare_image(b"header")
        open_image.assert_called_once()
        candidate.verify.assert_not_called()


class ModelRequestTests(unittest.TestCase):
    def test_context_is_sent_and_model_text_returned(self):
        response = StubResponse({"message": {"content": "Sichtbare Beschreibung."}})
        with mock.patch.object(app.requests, "post", return_value=response) as post:
            result = app.analyse_image(b"synthetic", "Frage", "seit gestern", ["Juckreiz"], "weitere Angabe")
        self.assertEqual(result, "Sichtbare Beschreibung.")
        body = post.call_args.kwargs["json"]
        self.assertIn("Dauer/Verlauf: seit gestern", body["messages"][1]["content"])
        self.assertIn("Begleitbeschwerden: Juckreiz", body["messages"][1]["content"])
        self.assertEqual(body["messages"][1]["images"], ["c3ludGhldGlj"])
        self.assertEqual(post.call_args.kwargs["timeout"], (10, 300))

    def test_empty_or_malformed_model_response_is_user_readable(self):
        for payload in ({"message": {"content": "  "}}, [], {"message": None}):
            with self.subTest(payload=payload), mock.patch.object(app.requests, "post", return_value=StubResponse(payload)):
                with self.assertRaisesRegex(RuntimeError, "keine Beschreibung|unerwartete Antwort"):
                    app.analyse_image(b"synthetic", "", "", [], "")

    def test_missing_model_has_setup_hint(self):
        with mock.patch.object(app.requests, "post", return_value=StubResponse({}, 404)):
            with self.assertRaisesRegex(RuntimeError, "ollama pull medgemma:4b"):
                app.analyse_image(b"synthetic", "", "", [], "")

    def test_network_timeout_is_not_swallowed(self):
        with mock.patch.object(app.requests, "post", side_effect=requests.Timeout):
            with self.assertRaises(requests.Timeout):
                app.analyse_image(b"synthetic", "", "", [], "")


class LocationSearchTests(unittest.TestCase):
    def test_distance_is_zero_for_same_point_and_correct_for_one_degree(self):
        self.assertAlmostEqual(app.distance_km(52.52, 13.405, 52.52, 13.405), 0)
        self.assertAlmostEqual(app.distance_km(0, 0, 0, 1), 111.195, places=2)

    def test_antimeridian_distance_takes_short_route(self):
        self.assertLess(app.distance_km(0, 179.9, 0, -179.9), 23)

    def test_invalid_coordinates_are_rejected(self):
        with self.assertRaises(ValueError):
            app.distance_km(91, 0, 0, 0)
        with self.assertRaises(ValueError):
            app.distance_km(float("nan"), 0, 0, 0)

    def test_geocode_empty_or_malformed_result_is_readable(self):
        invalid_results = ([], {"unexpected": True}, [{"lat": "1"}])
        for payload in invalid_results:
            with self.subTest(payload=payload):
                app.geocode.clear()
                with mock.patch.object(app.requests, "get", return_value=StubResponse(payload)):
                    with self.assertRaisesRegex(ValueError, "Diesen Ort konnten wir nicht finden"):
                        app.geocode("test-location-" + str(payload))
        for payload in ([{"lat": "nan", "lon": "0"}], [{"lat": "100", "lon": "0"}], [{"lat": "52.5", "lon": "181"}]):
            with self.subTest(payload=payload):
                app.geocode.clear()
                with mock.patch.object(app.requests, "get", return_value=StubResponse(payload)):
                    with self.assertRaisesRegex(ValueError, "keine gültigen Koordinaten"):
                        app.geocode("bad-coordinate-location-" + str(payload))

    def test_overpass_malformed_payload_is_readable(self):
        app.find_care_places.clear()
        with mock.patch.object(app.requests, "post", return_value=StubResponse([])):
            with self.assertRaisesRegex(ValueError, "unerwartetes Ergebnis"):
                app.find_care_places(52.5, 13.4, radius_m=7777)


class AppUiTests(unittest.TestCase):
    def test_ui_renders_and_shows_breathlessness_alert_without_image(self):
        from streamlit.testing.v1 import AppTest

        app_path = Path(__file__).resolve().parents[1] / "app.py"
        page = AppTest.from_file(str(app_path), default_timeout=10).run()
        self.assertFalse(page.exception)
        self.assertIn("App-Server übertragen", page.checkbox[0].label)
        page.text_area[0].set_value("Ich habe starke Atemnot")
        page.run()
        self.assertTrue(any("112" in str(item.value) for item in page.error))

    def test_successful_place_search_escapes_untrusted_map_data(self):
        from streamlit.testing.v1 import AppTest

        app.geocode.clear()
        app.find_care_places.clear()
        app_path = Path(__file__).resolve().parents[1] / "app.py"
        page = AppTest.from_file(str(app_path), default_timeout=10).run()
        next(field for field in page.text_input if field.label == "Ort für die Suche").set_value("Unit Test City")
        next(button for button in page.button if button.label == "Anlaufstellen suchen").click()
        places = StubResponse({"elements": [{
            "type": "node",
            "lat": 52.51,
            "lon": 13.41,
            "tags": {"name": '<img src=x onerror="alert(1)">', "amenity": "doctors", "addr:city": "Teststadt"},
        }]})
        location = StubResponse([{"lat": "52.5", "lon": "13.4", "display_name": "Unit Test City"}])
        with mock.patch("requests.get", return_value=location), mock.patch("requests.post", return_value=places):
            page.run()
        rendered = "\n".join(str(item.value) for item in page.markdown)
        self.assertIn("Arztpraxis", rendered)
        self.assertIn("Teststadt", rendered)
        self.assertIn("&lt;img", rendered)
        self.assertNotIn('<img src=x onerror="alert(1)">', rendered)


if __name__ == "__main__":
    unittest.main()
