import unittest
from decimal import Decimal
from fastapi.testclient import TestClient
from app import app

class PilotTest(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app, base_url="http://pilot.test")

    def calculate(self, tool, **values):
        return self.client.post("/api/solve", json={"tool": tool, "values": values})

    def check(self, tool, expected, unit, **values):
        response = self.calculate(tool, **values)
        self.assertEqual(response.status_code, 200, response.text)
        data = response.json()
        self.assertEqual(Decimal(data["value"]), Decimal(expected))
        self.assertEqual(data["unit"], unit)
        self.assertEqual(data["engine"], "deterministic")

    def test_ohm(self):
        self.check("ohm", ".2", "A", voltage="20", resistance="100")

    def test_negative_and_zero_voltage(self):
        self.check("ohm", "-.2", "A", voltage="-20", resistance="100")
        self.check("ohm", "0", "A", voltage="0", resistance="100")

    def test_divider_direction(self):
        self.check("divider", "8", "V", voltage="12", r_top="1000", r_bottom="2000")
        self.check("divider", "4", "V", voltage="12", r_top="2000", r_bottom="1000")

    def test_rc_units(self):
        self.check("rc", "1", "s", resistance="10000", capacitance_uf="100")
        self.check("rc", "0.0005", "s", resistance="100", capacitance_uf="5")

    def test_bad_values(self):
        for bad in ["0", "-1", "NaN", "Infinity", "1e999999999", "1e-999999999", "1e13", "100 Ω", 100, None]:
            with self.subTest(bad=bad):
                self.assertEqual(self.calculate("ohm", voltage="20", resistance=bad).status_code, 422)

    def test_wrong_shape(self):
        self.assertEqual(self.calculate("ohm", voltage="20").status_code, 422)
        self.assertEqual(self.calculate([], voltage="20").status_code, 422)
        self.assertEqual(self.calculate("open", path="anything").status_code, 422)
        self.assertEqual(self.calculate("ohm", voltage="20", resistance="100", extra="1").status_code, 422)

    def test_payload_cap_and_media(self):
        self.assertEqual(self.client.post("/api/solve", json={"long": "x"*2000}).status_code, 413)
        self.assertEqual(self.client.post("/api/solve", content="bad").status_code, 415)
        self.assertEqual(self.client.post("/api/solve", content="{bad", headers={"Content-Type":"application/json"}).status_code, 422)

    def test_routes_and_headers(self):
        self.assertEqual(self.client.get("/healthz").json(), {"status":"ok"})
        home = self.client.get("/")
        self.assertIn('lang="zh-Hant"', home.text)
        self.assertIn("frame-ancestors 'none'", home.headers["Content-Security-Policy"])
        for asset in ("/assets/app.js", "/assets/style.css"):
            self.assertEqual(self.client.get(asset).status_code, 200)
        for blocked in ("/api/chat", "/api/notifications", "/admin", "/openapi.json"):
            self.assertEqual(self.client.get(blocked).status_code, 404)

if __name__ == "__main__":
    unittest.main()
