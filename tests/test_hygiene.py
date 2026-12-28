import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from check_secrets import blocked_path, inspect


class HygieneTest(unittest.TestCase):
    def test_excluded_paths(self):
        for name in (".env", "outer/.env.local", ".env.example", "nested/PROD.ENV",
                     "scratch/.envrc", "models/admin-key.txt", "providers.local.json",
                     "openclaw.json", "results/gateway.jsonl", "backup.pem"):
            with self.subTest(name=name):
                self.assertTrue(blocked_path(name))

    def test_runtime_reference(self):
        inspect("provider", b"apiKey: '${BETELGEUSE_API_KEY}'")
        inspect("runner", b"api_key = os.environ.get('STRATA_API_KEY', '')")

    def test_example_rejections(self):
        for sample in ("apiKey" + ": " + repr("fixture"), "sk-" + "x" * 32, "Bearer " + "y" * 20,
                       "https://user" + ":example@localhost", "-----BEGIN " + "PRIVATE KEY-----"):
            with self.subTest(kind=sample[:4]):
                with self.assertRaises(ValueError) as error:
                    inspect("sample", sample.encode())
                self.assertNotIn(sample, str(error.exception))
