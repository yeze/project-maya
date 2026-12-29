#!/usr/bin/env python3
"""H1 observation report for expert prefetch (item 137): zero engine changes.

Reads an engine log (stderr/stdout) produced by a run with the prefetch arm off
(e.g. ``DS4_AHEAD=0``) and ``DS4_PROF=1``, and prints how much of a decode step
is spent waiting for the CPU lane (routed-expert misses): the go/no-go gate.
The primary number is the DS4_PROF "waiting for the CPU lane" GPU time divided
by the profiled window time (the GPU's blocked time is the upper bound of what
a prefetch could hide).  The CPU lane's own RAM-store read wait (STAT
``store_wait_ms``) and helper wait are reported separately, as are the STAT
streaming (PCIe) fraction and VRAM hit fraction; PCIe DMA wait is not timed
separately by the engine and is reported as n/a rather than estimated.

Usage: prefetch_h1_report.py --log engine.log [--threshold 0.05] [--out prefix]
Exit code: 0 report written; 2 no DS4_PROF window line (measurement missing).
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

SCHEMA_VERSION = 1
DEFAULT_THRESHOLD = 0.05  # H1: <5% of a step lost to CPU-lane waits -> suspend


def parse_prof_lines(text: str) -> list[dict]:
    """Parse DS4_PROF 'GPU per window' lines (single-line form; GPU0/GPU1 excluded)."""
    pat = re.compile(
        r"GPU per window \(DS4_PROF\): ([\d.]+) ms \(([\d.]+) rows: ([\d.]+) ms a row\) - "
        r"between layers ([\d.]+), attention ([\d.]+), routing \+ shared expert ([\d.]+), "
        r"experts gate/up ([\d.]+), waiting for the CPU lane ([\d.]+), down \+ post ([\d.]+)"
        r"(?:; (\d+) windows, ([\d.]+) rows a window)?")
    out = []
    for lineno, line in enumerate(text.splitlines(), 1):
        if ("GPU per window" in line and "(DS4_PROF)" in line and "attention detail" not in line
                and not line.lstrip().startswith("GPU0 ")):
            m = pat.search(line)
            if not m:
                out.append({"lineno": lineno, "parse_error": True})
                continue
            total, rows, _per_row, between, attn, routing, gate_up, wait_cpu, down_post = [
                float(x) for x in m.groups()[:9]]
            windows = int(m.group(10)) if m.group(10) is not None else 1
            rows_per_window = float(m.group(11)) if m.group(11) is not None else rows
            out.append({"lineno": lineno, "parse_error": False, "total_ms": total, "rows": rows,
                        "windows": max(1, windows), "rows_per_window": rows_per_window,
                        "between_ms": between, "attention_ms": attn, "routing_shared_ms": routing,
                        "gate_up_ms": gate_up, "wait_cpu_ms": wait_cpu, "down_post_ms": down_post})
    return out


def parse_stat_lines(text: str) -> list[dict]:
    """Parse 'STAT key=value ...' lines (serve/CLI interval stats)."""
    out = []
    for lineno, line in enumerate(text.splitlines(), 1):
        s = line.strip()
        if not s.startswith("STAT "):
            continue
        if "GPU per window" in s:
            continue
        rec = {"lineno": lineno}
        for tok in s.split()[1:]:
            if "=" not in tok:
                continue
            k, v = tok.split("=", 1)
            if k in ("ms_tok", "tok_s", "vram_hit", "cpu", "pcie", "store_wait_ms", "helper_ms", "ram", "draft_ms"):
                try:
                    rec[k] = float(v)
                except ValueError:
                    continue
        if rec:
            out.append(rec)
    return out


def parse_per_token_lines(text: str) -> list[dict]:
    """Parse the CLI 'decode per token:' line (host timers; optional)."""
    pat = re.compile(
        r"decode per token: layers ([\d.]+) ms \(of it: routing waits ([\d.]+), CPU lane ([\d.]+), "
        r"the rest host launches\), head wait ([\d.]+), Engram reads ([\d.]+)")
    out = []
    for lineno, line in enumerate(text.splitlines(), 1):
        m = pat.search(line)
        if m:
            layers, routing, cpu, head, engram = [float(x) for x in m.groups()]
            out.append({"lineno": lineno, "layers_ms": layers, "routing_wait_ms": routing,
                        "cpu_lane_ms": cpu, "head_wait_ms": head, "engram_reads_ms": engram})
    return out


def summarize(profs: list[dict], stats: list[dict], per_toks: list[dict], threshold: float = DEFAULT_THRESHOLD) -> dict:
    valid = [p for p in profs if not p.get("parse_error")]
    # each DS4_PROF summary line reports the average window's time and its window
    # count; weight by windows so multi-line logs are not summed as one window each.
    windows = sum(p["windows"] for p in valid)
    total_ms = sum(p["total_ms"] * p["windows"] for p in valid)
    wait_ms = sum(p["wait_cpu_ms"] * p["windows"] for p in valid)
    rows = sum(p["rows_per_window"] * p["windows"] for p in valid)
    share = (wait_ms / total_ms) if total_ms > 0 else None
    stat = stats[-1] if stats else {}
    per_tok = per_toks[-1] if per_toks else {}
    # CPU-lane own waits (independent observations; not the primary GPU-blocked share)
    store_wait = stat.get("store_wait_ms")
    helper_wait = stat.get("helper_ms")
    pcie_wait = None  # engine does not time PCIe/DMA waits separately (reported n/a, not estimated)
    miss_wait_components = {
        "gpu_wait_cpu_lane_ms_per_step": round(wait_ms / rows, 4) if rows > 0 else None,
        "gpu_wait_cpu_lane_share": round(share, 6) if share is not None else None,
        "store_wait_ms_per_token": store_wait,
        "helper_wait_ms_per_token": helper_wait,
        "host_cpu_lane_ms_per_token": per_tok.get("cpu_lane_ms"),
        "pcie_dma_wait_ms_per_token": pcie_wait,
        "pcie_streamed_expert_fraction": stat.get("pcie"),
        "vram_hit_fraction": stat.get("vram_hit"),
    }
    down_post_ms = sum(p["down_post_ms"] * p["windows"] for p in valid)
    down_post_share = (down_post_ms / total_ms) if total_ms > 0 else None
    reason = "no DS4_PROF window line"
    late_post_suspected = False
    verdict = "no_data"
    if share is not None:
        if share >= threshold:
            verdict, reason = "go", "stage 4 (CPU-lane wait) >= threshold"
        elif down_post_share is not None and down_post_share > 0.5:
            # Under LATE_POST/MOE_LATE_PART the GPU waits for the CPU lane inside the
            # down+post kernel, so stage 4 reads ~0 while stage 5 dominates.  That is a
            # timing-point gap, not evidence that miss wait is small.
            verdict, reason = "indeterminate", "stage 4 ~0 while down+post > 50%: CPU-lane wait likely inside late_post; run an arm with LATE_POST=0 or add explicit timing"
            late_post_suspected = True
        else:
            verdict, reason = "suspend", "stage 4 (CPU-lane wait) < threshold"
    return {
        "schema_version": SCHEMA_VERSION,
        "samples": {"prof_windows": windows, "prof_lines": len(valid),
                    "prof_bad_lines": len([p for p in profs if p.get("parse_error")]),
                    "stat_lines": len(stats), "per_token_lines": len(per_toks), "rows": round(rows, 4)},
        "threshold": threshold,
        "verdict": verdict,
        "verdict_reason": reason,
        "late_post_layout_suspected": late_post_suspected,
        "primary": {"metric": "DS4_PROF GPU wait for the CPU lane / total profiled time (weighted by windows)",
                    "total_ms": round(total_ms, 3), "wait_cpu_ms": round(wait_ms, 3),
                    "share": None if share is None else round(share, 6),
                    "ms_per_row": None if rows <= 0 else round(wait_ms / rows, 4),
                    "step_ms_per_row": None if rows <= 0 else round(total_ms / rows, 4),
                    "down_post_share": None if down_post_share is None else round(down_post_share, 6)},
        "components": miss_wait_components,
        "timing_points": {
            "primary": "DS4_PROF stage 4 (waiting for the CPU lane): GPU time blocked while the CPU lane runs its routed experts; upper bound of hideable miss wait",
            "store_wait_ms": "STAT store_wait_ms: CPU lane's own wait for RAM-store reads (per token); lower-bound I/O component",
            "helper_ms": "STAT helper_ms: service-thread waits for helper GPU answers",
            "pcie_dma_wait_ms_per_token": "n/a: not timed separately by the engine; STAT pcie is the streamed-expert fraction only",
            "cpu_lane_ms": "CLI decode per token CPU lane host time (includes compute + waits; not GPU-blocked time)",
        },
        "rate_source": "measured (log parse; no estimated numbers)",
    }


def render_md(rep: dict) -> str:
    p = rep["primary"]; s = rep["samples"]; c = rep["components"]
    lines = [
        "# Prefetch H1 observation report (item 137)",
        "",
        f"schema v{rep['schema_version']}; threshold {rep['threshold']:.3f}; **verdict: {rep['verdict']}** ({rep['verdict_reason']})",
        "",
        f"- samples: prof windows {s['prof_windows']} ({s['prof_lines']} lines, bad {s['prof_bad_lines']}), STAT lines {s['stat_lines']}, rows {s['rows']}",
        f"- primary: {p['metric']} = {p['wait_cpu_ms']} ms / {p['total_ms']} ms = **{p['share']}**"
        f" ({p['ms_per_row']} ms/row wait of {p['step_ms_per_row']} ms/row step)",
        f"- components: GPU wait {c['gpu_wait_cpu_lane_ms_per_step']} ms/step; CPU-lane RAM-store wait "
        f"{c['store_wait_ms_per_token']} ms/tok; helper wait {c['helper_wait_ms_per_token']} ms/tok; "
        f"PCIe DMA wait {c['pcie_dma_wait_ms_per_token']} (n/a); streamed fraction {c['pcie_streamed_expert_fraction']}; "
        f"VRAM hit {c['vram_hit_fraction']}",
        "",
        "Timing points: " + "; ".join(f"{k}: {v}" for k, v in rep["timing_points"].items()),
    ]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="H1 observation (CPU-lane wait share) from an engine log")
    ap.add_argument("--log", required=True, help="engine log with DS4_PROF=1 (and optional STAT lines)")
    ap.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    ap.add_argument("--out", help="output prefix (.json/.md); default prints only")
    a = ap.parse_args(argv)
    text = Path(a.log).read_text(encoding="utf-8", errors="replace")
    prof = parse_prof_lines(text)
    stats = parse_stat_lines(text)
    per_tok = parse_per_token_lines(text)
    if not any(not x["parse_error"] for x in prof):
        print("prefetch_h1_report: no DS4_PROF 'GPU per window' line (run with DS4_PROF=1)", file=sys.stderr)
        # still write an empty report so the missing arm is explicit
    rep = summarize(prof, stats, per_tok, a.threshold)
    md = render_md(rep)
    print(md, end="")
    if a.out:
        out = Path(a.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        (out.parent / (out.name + ".json")).write_text(json.dumps(rep, ensure_ascii=False, indent=1, sort_keys=True) + "\n")
        (out.parent / (out.name + ".md")).write_text(md)
    return 0 if rep["verdict"] != "no_data" else 2


if __name__ == "__main__":
    raise SystemExit(main())
