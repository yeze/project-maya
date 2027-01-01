#!/usr/bin/env python3
import json, pathlib, sys, tempfile, unittest
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent / "ds4"))
import mem_ledger_report as r  # noqa: E402

M = {"gpu_map": [{"total": 1000, "free": 100, "parts": {"weights": 300, "kv": 100, "prompt": 200, "pool": 200, "rest": 100}}]}


class ReportTest(unittest.TestCase):
    def test_states_and_reconcile(self):
        rep = r.build_report(M, 50)
        g = rep["gpus"][0]
        self.assertEqual(g["ledger_used_bytes"], 900)
        self.assertEqual(g["observed_used_bytes"], 900)
        self.assertFalse(g["conservative"])
        self.assertEqual(g["totals"], {"committed": 400, "cache": 400, "unknown": 100})
        st = {e["part"]: e["state"] for e in g["entries"]}
        self.assertEqual(st, {"weights": "committed", "kv": "committed", "prompt": "cache",
                              "pool": "cache", "rest": "unknown"})

    def test_mismatch_marks_conservative(self):
        m = {"gpu_map": [{"total": 1000, "free": 300, "parts": {"weights": 300, "prompt": 200}}]}
        rep = r.build_report(m, 50)
        g = rep["gpus"][0]
        self.assertEqual(g["observed_used_bytes"], 700)
        self.assertEqual(g["diff_bytes"], 200)
        self.assertTrue(g["conservative"] and not g["reconcile_ok"] and rep["sum"]["conservative"])

    def test_missing_gpu_map_and_determinism(self):
        rep = r.build_report({}, 50)
        self.assertEqual(rep["gpus"], [])
        a = json.dumps(r.build_report(M, 50), sort_keys=True)
        b = json.dumps(r.build_report(M, 50), sort_keys=True)
        self.assertEqual(a, b)
        self.assertEqual(r.render_md(rep), r.render_md(rep))

    def test_cli_writes(self):
        with tempfile.TemporaryDirectory() as d:
            p = pathlib.Path(d) / "metrics.json"; p.write_text(json.dumps(M))
            out = pathlib.Path(d) / "o" / "ledger"
            self.assertEqual(r.main(["--metrics", str(p), "--out", str(out)]), 0)
            self.assertIn("Memory ledger observe report", (out.parent / (out.name + ".md")).read_text())
            self.assertEqual(json.loads((out.parent / (out.name + ".json")).read_text())["schema_version"], 1)


if __name__ == "__main__":
    unittest.main()
