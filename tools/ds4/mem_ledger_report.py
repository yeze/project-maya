#!/usr/bin/env python3
"""Observe-only VRAM ledger report (item 141, slice 3).

Reads the engine's existing ``/metrics`` JSON (gpu_map parts/total/free; no engine
change) and lays every byte into the ledger's states: Committed (weights/kv/act/
helper/vision/tp), Cache (prompt/drafter/pool), Unknown (rest), then reconciles
the accounted bytes against total-free.  A difference past the tolerance marks
the report conservative (no eviction would be allowed).  Deterministic JSON +
Markdown; no eviction and no writes.

Usage: mem_ledger_report.py --metrics metrics.json [--tolerance-bytes N] [--out prefix]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

SCHEMA_VERSION = 1
COMMITTED_PARTS = ("weights", "kv", "act", "helper", "vision", "vision_own", "tp")
CACHE_PARTS = ("prompt", "drafter", "pool")
UNKNOWN_PARTS = ("rest",)


def entry_state(part: str) -> str:
    if part in COMMITTED_PARTS:
        return "committed"
    if part in CACHE_PARTS:
        return "cache"
    return "unknown"


def build_report(metrics: dict, tolerance_bytes: int | None = None) -> dict:
    gpus = metrics.get("gpu_map") or []
    out_gpus = []
    for gi, g in enumerate(gpus):
        parts = g.get("parts") or {}
        total = int(g.get("total") or 0)
        free = int(g.get("free") or 0)
        entries = []
        tot = {"committed": 0, "cache": 0, "unknown": 0}
        for part in sorted(parts):
            b = int(parts.get(part) or 0)
            if b <= 0:
                continue
            st = entry_state(part)
            if st not in tot:
                st = "unknown"
            tot[st] += b
            entries.append({"id": f"gpu{gi}:{part}", "gpu": gi, "part": part, "state": st,
                            "bytes": b, "owner": "existing-owner", "kind": part})
        used = tot["committed"] + tot["cache"] + tot["unknown"]
        observed = max(0, total - free)
        diff = abs(used - observed)
        tol = tolerance_bytes if tolerance_bytes is not None else max(1, total // 20)
        conservative = diff > tol
        out_gpus.append({
            "gpu": gi,
            "total_bytes": total, "free_bytes": free,
            "ledger_used_bytes": used, "observed_used_bytes": observed,
            "diff_bytes": diff, "tolerance_bytes": tol, "conservative": conservative,
            "totals": tot, "entries": entries,
            "reconcile_ok": not conservative,
        })
    return {
        "schema_version": SCHEMA_VERSION,
        "observe_only": True,
        "gpus": out_gpus,
        "sum": {
            "total_bytes": sum(x["total_bytes"] for x in out_gpus),
            "free_bytes": sum(x["free_bytes"] for x in out_gpus),
            "ledger_used_bytes": sum(x["ledger_used_bytes"] for x in out_gpus),
            "observed_used_bytes": sum(x["observed_used_bytes"] for x in out_gpus),
            "committed": sum(x["totals"]["committed"] for x in out_gpus),
            "cache": sum(x["totals"]["cache"] for x in out_gpus),
            "unknown": sum(x["totals"]["unknown"] for x in out_gpus),
            "conservative": any(x["conservative"] for x in out_gpus),
        },
        "rate_source": "measured (engine /metrics gpu_map parts, no estimates)",
    }


def render_md(rep: dict) -> str:
    s = rep["sum"]
    lines = [
        "# Memory ledger observe report (item 141)",
        "",
        f"schema v{rep['schema_version']}; observe only (no eviction); conservative={s['conservative']}",
        "",
        f"- GPUs: {len(rep['gpus'])}",
        f"- total {s['total_bytes']} B, free {s['free_bytes']} B, ledger used {s['ledger_used_bytes']} B, "
        f"observed used {s['observed_used_bytes']} B",
        f"- states: committed {s['committed']} B, cache {s['cache']} B, unknown {s['unknown']} B",
        "",
        "| gpu | part | state | bytes |",
        "| --- | --- | --- | ---: |",
    ]
    for g in rep["gpus"]:
        for e in g["entries"]:
            lines.append(f"| {e['gpu']} | {e['part']} | {e['state']} | {e['bytes']} |")
    for g in rep["gpus"]:
        lines.append("")
        lines.append(f"gpu{g['gpu']}: ledger {g['ledger_used_bytes']} / observed {g['observed_used_bytes']} "
                     f"(diff {g['diff_bytes']}, tol {g['tolerance_bytes']}, reconcile_ok={g['reconcile_ok']})")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="observe-only VRAM ledger report from /metrics")
    ap.add_argument("--metrics", required=True)
    ap.add_argument("--tolerance-bytes", type=int)
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    metrics = json.loads(Path(a.metrics).read_text(encoding="utf-8", errors="replace"))
    rep = build_report(metrics, a.tolerance_bytes)
    md = render_md(rep)
    print(md, end="")
    if a.out:
        out = Path(a.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        (out.parent / (out.name + ".json")).write_text(json.dumps(rep, ensure_ascii=False, indent=1, sort_keys=True) + "\n")
        (out.parent / (out.name + ".md")).write_text(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
