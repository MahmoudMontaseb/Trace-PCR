import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from starlette.testclient import TestClient

from tracepcr import dashboard
from tracepcr.geo import IntakeError
from test_intake import MATRIX


class SeriesInputTests(unittest.TestCase):
    def test_container_limits_provider_selection(self):
        with patch.dict("os.environ", TRACE_CONTAINER="1"):
            self.assertEqual(dashboard.available_modes(), {"live", "gemini", "cloud"})

    def test_docker_hides_old_simulation_and_rejects_new_ones(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict("os.environ", TRACE_CONTAINER="1"), patch.object(dashboard, "STORE", Path(tmp)):
            old = Path(tmp) / ("a" * 32)
            old.mkdir()
            dashboard.save(old / "chat.json", {"id": old.name, "mode": "demo", "status": "plan"})
            with TestClient(dashboard.app, base_url="http://localhost", headers={"X-Trace-Client": "dashboard"}) as client:
                self.assertEqual(client.get("/api/capabilities").json()["modes"], ["cloud", "gemini", "live"])
                self.assertEqual(client.get("/api/chats").json(), [])
                self.assertTrue((old / "chat.json").exists())
                for mode in ("demo", "auto", "local"):
                    self.assertEqual(client.post(f"/api/chats?mode={mode}&study=GSE41998").status_code, 400)

    def test_series_link_uses_only_canonical_ncbi_address(self):
        with tempfile.TemporaryDirectory() as directory:
            input_path = Path(directory) / "series"
            with patch.object(dashboard.httpx, "stream") as stream:
                stream.return_value.__enter__.return_value.iter_raw.return_value = [b"matrix"]
                dashboard.fetch_series("GSE12345", input_path)
                self.assertEqual(input_path.read_bytes(), b"matrix")
                self.assertEqual(stream.call_args.args[1],
                                 "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE12nnn/GSE12345/matrix/GSE12345_series_matrix.txt.gz")
                self.assertFalse(stream.call_args.kwargs["follow_redirects"])
                with self.assertRaises(IntakeError):
                    dashboard.fetch_series("https://example.org/GSE12345", input_path)
                self.assertEqual(stream.call_count, 1)

    def test_series_inspection_rejects_wrong_accession(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(dashboard, "STORE", Path(directory)), \
                patch.object(dashboard, "fetch_series", side_effect=lambda _, path: path.write_text(MATRIX)), \
                TestClient(dashboard.app, base_url="http://localhost", headers={"X-Trace-Client": "dashboard"}) as client:
            endpoint = "/api/chats/batch?mode=demo"
            self.assertEqual(client.post(endpoint, files={"series": (None, "file:///tmp")}).status_code, 400)
            response = client.post(endpoint, files={"series": (None, "GSE12345")})
            url = "/api/chats/" + response.json()["id"]
            for _ in range(50):
                result = client.get(url).json()
                if result["status"] != "queued":
                    break
                time.sleep(.1)
            self.assertEqual(result["status"], "error")
            self.assertIn("GSE12345", result["error"])
            self.assertEqual(client.post(url + "/run?scope=project").status_code, 409)

