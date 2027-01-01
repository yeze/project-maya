#!/usr/bin/env python3
"""Unit tests for tools/ds4/floor_report.py (synthetic pack; no GPU/log needed)."""
import json
import pathlib
import sys
import tempfile
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent / "ds4"))
import floor_report as fr  # noqa: E402


def pack_files(d):
    d = pathlib.Path(d)
    (d / "ds4.txt").write_text(
        "n_routed_experts 4\nnum_experts_per_tok 1\n"
        "dspark_n_routed_experts 2\ndspark_num_experts_per_tok 1\n")
    (d / "tensors.txt").write_text("\n".join([
        "file 0 a.gguf",
        "t layers.0.ffn.experts.0.w1.weight Q2_K 0 0 100 4 4",
        "t layers.0.ffn.experts.1.w1.weight Q2_K 0 100 300 4 4",
        "t layers.1.ffn.experts.0.w1.weight Q2_K 0 400 800 4 4",
        "t layers.0.ffn.shared_experts.w1.weight Q6_K 0 1200 50 4 4",
        "t layers.0.attn.wq_a.weight F32 0 1250 40 4",
        "t layers.0.attn.indexer.wq_b.weight F32 0 1290 5 4",
        "t layers.0.engram.embed.weight Q8_0 0 1295 1000 4",
        "t layers.0.ffn.gate.weight F32 0 2295 10 4",
        "t head.weight Q6_K 0 2305 30 4 4",
        "t embed.weight Q8_0 0 2335 999 4 4",
        "t mtp.0.ffn.experts.0.w1.weight MXFP4 0 3334 80 4 4",
        "t mtp.0.attn.wq_b.weight F32 0 3414 20 4",
    ]) + "\n")
    return d


RATES = {
    "measured": ["vram_stream_gbps", "launch_ms"],
    "vram_stream_gbps": {"value_gbps": 10.0, "source": "measured"},
    "launch_ms": 0.5,
}


class FloorReportTest(unittest.TestCase):
    def test_role_bytes_and_active_experts(self):
        with tempfile.TemporaryDirectory() as d:
            p = pack_files(d)
            ts = fr.read_tensors(p / "tensors.txt")
            ds = fr.read_ds4(p / "ds4.txt")
            b = fr.bytes_by_role(ts, ds)["roles"]
            # routed: (100+300)*1/4 + 800*1/4 = 100 + 200
            self.assertAlmostEqual(b["routed_expert"], 300)
            self.assertEqual(b["shared_expert"], 50)
            self.assertEqual(b["attention"], 40)     # indexer is its own role
            self.assertEqual(b["indexer"], 5)
            self.assertEqual(b["readout"], 30)
            self.assertEqual(b["drafter"], 20 + 80 * 1 / 2)  # non-expert + k/E of experts
            self.assertEqual(b["other"], 10)
            self.assertIsNone(b["engram"])           # table is not read whole
            self.assertEqual(fr.role_of("embed.weight"), "inactive")

    def test_one_row_floor_and_cpu_split(self):
        self.assertAlmostEqual(fr.floor_ms(300, RATES, "routed_expert")[0],
                               300 / 10e9 * 1e3 + 0.5)
        rates = dict(RATES)
        rates["cpu_stream_gbps"] = {"value_gbps": 1.0, "source": "measured"}
        rates["cpu_compute_gops"] = {"value_gbps": 1.0, "source": "measured"}
        rates["cpu_ops_per_byte"] = 0.1
        f, src = fr.floor_ms(300, rates, "routed_expert", cpu_share=1.0)
        # stream 300/1e9*1e3 = 0.0003 ms; compute 300*0.1/(1e9)*1e3 = 0.00003 ms; + launch
        self.assertAlmostEqual(f, 0.0003 + 0.5)
        self.assertEqual(src, "measured")

    def test_estimated_rate_never_gets_priority(self):
        with tempfile.TemporaryDirectory() as d:
            p = pack_files(d)
            ts = fr.read_tensors(p / "tensors.txt")
            ds = fr.read_ds4(p / "ds4.txt")
            est = {"vram_stream_gbps": 10.0, "launch_ms": 0.5}  # plain numbers = estimated
            rep = fr.build_report(ts, ds, est, {"roles": {"routed_expert": 5.0}}, decode_ms=7.0)
            row = next(r for r in rep["roles"] if r["role"] == "routed_expert")
            self.assertEqual(row["rate_source"], "estimated")
            self.assertIsNone(row["priority"])
            rep2 = fr.build_report(ts, ds, RATES, {"roles": {"routed_expert": 5.0}}, decode_ms=7.0)
            row2 = next(r for r in rep2["roles"] if r["role"] == "routed_expert")
            self.assertEqual(row2["rate_source"], "measured")
            self.assertIsNotNone(row2["priority"])

    def test_schema_residual_and_determinism(self):
        with tempfile.TemporaryDirectory() as d:
            p = pack_files(d)
            ts = fr.read_tensors(p / "tensors.txt")
            ds = fr.read_ds4(p / "ds4.txt")
            m = {"roles": {"routed_expert": 4.0, "shared_expert": 1.0}}
            a = fr.build_report(ts, ds, RATES, m, decode_ms=7.0)
            b = fr.build_report(ts, ds, RATES, m, decode_ms=7.0)
            self.assertEqual(json.dumps(a, sort_keys=True), json.dumps(b, sort_keys=True))
            self.assertEqual(a["schema_version"], 1)
            self.assertAlmostEqual(a["residual_ms"], 2.0)
            self.assertAlmostEqual(a["residual_share"], round(2.0 / 7.0, 4))
            req = {"role", "quant_class", "backend", "bytes_per_step", "measured_ms",
                   "floor_ms", "gap_ms", "share_of_step", "priority", "rate_source",
                   "uncertainty", "note"}
            for r in a["roles"]:
                self.assertTrue(req <= set(r), r)
            # total bytes of measured/known roles are positive where expected
            self.assertEqual(next(r for r in a["roles"] if r["role"] == "shared_expert")["measured_ms"], 1.0)

    def test_prof_log_mapping(self):
        line = ("GPU per window (DS4_PROF): 12.00 ms (4.00 rows: 3.00 ms a row) - between layers 1.00, "
                "attention 4.00, routing + shared expert 2.00, experts gate/up 2.50, waiting for the CPU lane 0.50, "
                "down + post 2.00; 1 windows, 4.00 rows a window")
        with tempfile.TemporaryDirectory() as d:
            p = pathlib.Path(d) / "engine.log"; p.write_text("noise\n" + line + "\n")
            m = fr.parse_prof_log(p)
            self.assertAlmostEqual(m["routed_expert"], 5.0)  # 2.5 + 0.5 + 2.0
            self.assertAlmostEqual(m["shared_expert"], 2.0)
            self.assertAlmostEqual(m["attention"], 4.0)
            self.assertAlmostEqual(m["other"], 1.0)
            self.assertAlmostEqual(m["total_ms"], 12.0)

    def test_cli_writes_json_and_md(self):
        with tempfile.TemporaryDirectory() as d:
            p = pack_files(d)
            rates = pathlib.Path(d) / "rates.json"; rates.write_text(json.dumps(RATES))
            metrics = pathlib.Path(d) / "m.json"
            metrics.write_text(json.dumps({"decode_ms": 7.0, "roles": {"routed_expert": 4.0}}))
            out = pathlib.Path(d) / "out" / "report"
            rc = fr.main(["--pack", str(p), "--rates", str(rates), "--metrics", str(metrics),
                          "--out", str(out)])
            self.assertEqual(rc, 0)
            rep = json.loads((out.parent / (out.name + ".json")).read_text())
            md = (out.parent / (out.name + ".md")).read_text()
            self.assertEqual(rep["schema_version"], 1)
            self.assertIn("residual_ms", md)
            self.assertIn("DS4 decode-floor report", md)
            self.assertIn("routed_expert", md)


if __name__ == "__main__":
    unittest.main()
