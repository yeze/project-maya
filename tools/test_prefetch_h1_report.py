#!/usr/bin/env python3
"""CPU-only tests for tools/ds4/prefetch_h1_report.py."""
import json
import pathlib
import sys
import tempfile
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent / "ds4"))
import prefetch_h1_report as r  # noqa: E402

PROF = ("GPU per window (DS4_PROF): 12.00 ms (4.00 rows: 3.00 ms a row) - between layers 1.00, "
        "attention 4.00, routing + shared expert 2.00, experts gate/up 2.50, waiting for the CPU lane 1.50, "
        "down + post 1.00; 1 windows, 4.00 rows a window")
STAT = ("STAT ms_tok=3.00 tok_s=10.0 vram_hit=0.60 cpu=0.40 pcie=0.00 store_wait_ms=0.20 "
        "helper_ms=0.00 ram=0.10")
PER = ("decode per token: layers 2.80 ms (of it: routing waits 0.10, CPU lane 0.90, the rest host launches), "
       "head wait 0.05, Engram reads 0.02")


class H1ReportTest(unittest.TestCase):
    def test_parse_and_verdict_go(self):
        prof = r.parse_prof_lines("noise\n" + PROF + "\n")
        self.assertEqual(len(prof), 1)
        p = prof[0]
        self.assertFalse(p["parse_error"])
        self.assertAlmostEqual(p["wait_cpu_ms"], 1.5)
        self.assertAlmostEqual(p["total_ms"], 12.0)
        rep = r.summarize(prof, r.parse_stat_lines(STAT), r.parse_per_token_lines(PER), 0.05)
        self.assertEqual(rep["verdict"], "go")  # 1.5/12 = 0.125 >= 0.05
        self.assertAlmostEqual(rep["primary"]["share"], 0.125)
        self.assertAlmostEqual(rep["primary"]["ms_per_row"], 0.375)
        self.assertAlmostEqual(rep["components"]["store_wait_ms_per_token"], 0.2)
        self.assertIsNone(rep["components"]["pcie_dma_wait_ms_per_token"])
        self.assertEqual(rep["samples"]["prof_windows"], 1)

    def test_suspend_below_threshold_and_aggregate(self):
        low = PROF.replace("waiting for the CPU lane 1.50", "waiting for the CPU lane 0.30")
        rep = r.summarize(r.parse_prof_lines(low + "\n" + low + "\n"), [], [], 0.05)
        self.assertEqual(rep["verdict"], "suspend")  # 0.3/12 = 0.025
        self.assertEqual(rep["samples"]["prof_windows"], 2)
        self.assertAlmostEqual(rep["samples"]["rows"], 8.0)
        self.assertAlmostEqual(rep["primary"]["share"], 0.025)

    def test_window_count_tail_is_sampled_not_one(self):
        line = ("GPU per window (DS4_PROF): 75.39 ms (4.50 rows: 16.75 ms a row) - between layers 0.13, "
                "attention 12.89, routing + shared expert 5.02, experts gate/up 0.19, waiting for the CPU lane 4.96, "
                "down + post 52.20; 14 windows, 4.50 rows a window")
        prof = r.parse_prof_lines(line + "\n")
        self.assertEqual(prof[0]["windows"], 14)
        self.assertAlmostEqual(prof[0]["rows_per_window"], 4.5)
        rep = r.summarize(prof, [], [], 0.05)
        self.assertEqual(rep["samples"]["prof_windows"], 14)
        self.assertAlmostEqual(rep["samples"]["rows"], 63.0)
        self.assertAlmostEqual(rep["primary"]["share"], round(4.96 / 75.39, 6))
        self.assertAlmostEqual(rep["primary"]["total_ms"], round(75.39 * 14, 3))
        self.assertAlmostEqual(rep["primary"]["wait_cpu_ms"], round(4.96 * 14, 3))
        self.assertEqual(rep["verdict"], "go")

    def test_late_post_dominated_is_indeterminate_not_suspend(self):
        # production LATE_POST layout: stage 4 ~0 but down+post holds the CPU-lane wait
        late = ("GPU per window (DS4_PROF): 211.19 ms (4.09 rows: 51.66 ms a row) - between layers 0.12, "
                "attention 16.37, routing + shared expert 5.11, experts gate/up 0.00, waiting for the CPU lane 0.00, "
                "down + post 189.58; 34 windows, 4.09 rows a window")
        rep = r.summarize(r.parse_prof_lines(late + "\n"), [], [], 0.05)
        self.assertEqual(rep["verdict"], "indeterminate")
        self.assertTrue(rep["late_post_layout_suspected"])
        self.assertGreater(rep["primary"]["down_post_share"], 0.5)

    def test_missing_prof_is_no_data_and_cli_exit_2(self):
        with tempfile.TemporaryDirectory() as d:
            p = pathlib.Path(d) / "engine.log"
            p.write_text(STAT + "\n", encoding="utf-8")
            out = pathlib.Path(d) / "rep" / "h1"
            rc = r.main(["--log", str(p), "--out", str(out)])
            self.assertEqual(rc, 2)
            rep = json.loads((out.parent / (out.name + ".json")).read_text())
            self.assertEqual(rep["verdict"], "no_data")
            self.assertIsNone(rep["primary"]["share"])

    def test_bad_line_ignored_and_determinism(self):
        bad = "GPU per window (DS4_PROF): nope"
        prof = r.parse_prof_lines(bad + "\n" + PROF + "\n")
        self.assertEqual(len(prof), 2)
        self.assertTrue(prof[0]["parse_error"])
        rep1 = r.summarize(prof, r.parse_stat_lines(STAT), r.parse_per_token_lines(PER))
        rep2 = r.summarize(prof, r.parse_stat_lines(STAT), r.parse_per_token_lines(PER))
        self.assertEqual(json.dumps(rep1, sort_keys=True), json.dumps(rep2, sort_keys=True))
        self.assertEqual(r.render_md(rep1), r.render_md(rep2))
        self.assertIn("verdict: go", r.render_md(rep1))

    def test_cli_writes_json_md(self):
        with tempfile.TemporaryDirectory() as d:
            p = pathlib.Path(d) / "engine.log"; p.write_text(PROF + "\n" + STAT + "\n" + PER + "\n", encoding="utf-8")
            out = pathlib.Path(d) / "out" / "h1"
            rc = r.main(["--log", str(p), "--out", str(out), "--threshold", "0.05"])
            self.assertEqual(rc, 0)
            rep = json.loads((out.parent / (out.name + ".json")).read_text())
            self.assertEqual(rep["verdict"], "go")
            self.assertIn("Prefetch H1 observation report", (out.parent / (out.name + ".md")).read_text())


if __name__ == "__main__":
    unittest.main()
