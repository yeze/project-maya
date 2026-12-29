#!/usr/bin/env python3
"""Decode-floor report for a DS4 pack (read-only; no engine changes).

Reads a pack's ``tensors.txt`` / ``ds4.txt`` (the pack's own metadata) and optionally
DS4_PROF / metrics input, and writes a deterministic JSON + Markdown report that puts
each decode role's bytes, measured time, floor time and gap in one table.  A floor is
``bytes / stream_rate + launch`` (one decode row); CPU roles also get
``max(bytes / stream_rate, ops / compute_rate) + sync``.  Rates and measured times are
explicitly marked ``measured`` or ``estimated``; an estimated rate never enters the
priority ranking.

Schema version: 1.  See ``--help`` for inputs.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 1
ROLES = ("routed_expert", "shared_expert", "attention", "indexer", "engram",
         "readout", "drafter", "other")
GB = 1e9
ROLE_NOTES = {
    "routed_expert": "unique routed experts per token (k/E of the layer's expert matrices)",
    "shared_expert": "shared-expert matrices every layer reads (routing weights are in other)",
    "attention": "attention matrices of all layers (indexer matrices counted in indexer)",
    "indexer": "indexer weights; measured time is inside attention's core (not separable)",
    "engram": "on-demand Engram row bytes; table is not read whole",
    "readout": "lm_head/readout matrix",
    "drafter": "DSpark blocks: active experts (k_d/E_d) plus non-expert blocks",
    "other": "gates, norms, hc, and any weight not in the roles above (excluding vision/embed)",
}
UNMEASURED = ("indexer", "engram", "readout", "drafter")  # no dedicated DS4_PROF stage


def read_ds4(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split(None, 1)
        if len(parts) == 2:
            out[parts[0]] = parts[1]
    return out


def read_tensors(path: Path) -> list[dict[str, Any]]:
    """Parse tensors.txt lines: t <name> <type> <file> <offset> <bytes> <dim>...

    Only summary bytes/type/name are used; the pack's own reader remains the owner of
    the file format (the line layout is the one pack_gguf.py / the engine's loader
    writes)."""
    tensors: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        f = line.split()
        if len(f) < 6 or f[0] != "t":
            continue
        try:
            file_i = int(f[3]); off = int(f[4]); size = int(f[5])
        except ValueError:
            continue
        tensors.append({"name": f[1], "type": f[2], "file": file_i, "offset": off,
                        "bytes": size, "dims": [int(x) for x in f[6:] if x.lstrip("-").isdigit()]})
    return tensors


def role_of(name: str) -> str:
    if name.startswith("layers.") and ".ffn.experts." in name:
        return "routed_expert"
    if name.startswith("layers.") and ".ffn.shared_experts." in name:
        return "shared_expert"
    if name.startswith("layers.") and ".attn.indexer." in name:
        return "indexer"
    if name.startswith("layers.") and ".attn." in name:
        return "attention"
    if name.startswith("layers.") and ".engram." in name:
        return "engram"
    if name.startswith("mtp."):
        return "drafter"
    if name == "head.weight":
        return "readout"
    if name in ("embed.weight",) or name.startswith(("vision.", "aligner.")):
        return "inactive"
    return "other"


def quant_class(tensors: list[dict[str, Any]], role: str) -> str:
    """The dominant quant type of a role, e.g. 'IQ3_XXS' (or 'mixed' when no type has >50%)."""
    counts: dict[str, int] = {}
    for t in tensors:
        if role_of(t["name"]) == role:
            counts[t["type"]] = counts.get(t["type"], 0) + t["bytes"]
    if not counts:
        return "n/a"
    total = sum(counts.values())
    top, n = max(counts.items(), key=lambda kv: kv[1])
    return top if n * 2 > total else "mixed"


def bytes_by_role(tensors: list[dict[str, Any]], ds4: dict[str, str],
                  extra_bytes: dict[str, float] | None = None) -> dict[str, Any]:
    """Per-decode-step bytes for every role.  Values are None when the pack does not say."""
    extra = extra_bytes or {}
    E = int(float(ds4.get("n_routed_experts", "0") or 0))
    k = int(float(ds4.get("num_experts_per_tok", "0") or 0))
    De = int(float(ds4.get("dspark_n_routed_experts", "0") or 0))
    Dk = int(float(ds4.get("dspark_num_experts_per_tok", "0") or 0))
    layer_routed: dict[str, int] = {}
    total_routed = 0
    drafter_experts = 0
    drafter_other = 0
    per_role = {r: 0 for r in ROLES}
    eng_table = 0
    for t in tensors:
        r = role_of(t["name"])
        b = t["bytes"]
        if r == "routed_expert":
            m = re.match(r"layers\.(\d+)\.ffn\.experts\.", t["name"])
            key = m.group(1) if m else "?"
            layer_routed[key] = layer_routed.get(key, 0) + b
            total_routed += b
        elif r == "drafter":
            if ".ffn.experts." in t["name"]:
                drafter_experts += b
            else:
                drafter_other += b
        elif r == "engram":
            eng_table += b
        elif r == "inactive":
            continue
        else:
            per_role[r] += b
    # routed: per layer k/E of its experts; layer totals may differ (mixed quants)
    if E > 0 and k > 0 and layer_routed:
        per_role["routed_expert"] = sum(v * k / E for v in layer_routed.values())
    else:
        per_role["routed_expert"] = None  # type: ignore[assignment]
    per_role["drafter"] = (drafter_other + (drafter_experts * Dk / De if De > 0 and Dk > 0 else 0)
                           if (drafter_experts or drafter_other) else 0)
    per_role["engram"] = extra.get("engram_bytes_per_step")
    if per_role["engram"] is None:
        per_role["engram"] = None  # type: ignore[assignment]
    # indexer is a subset of attention's measured core but has its own bytes
    if "indexer_bytes_per_step" in extra:
        per_role["indexer"] = float(extra["indexer_bytes_per_step"])
    if "readout_bytes_per_step" in extra:
        per_role["readout"] = float(extra["readout_bytes_per_step"])
    out: dict[str, Any] = {
        "roles": per_role,
        "routed_total_bytes": total_routed,
        "engram_table_bytes": eng_table,
        "extra": {"kv_bytes_per_step": extra.get("kv_bytes_per_step"),
                  "activation_bytes_per_step": extra.get("activation_bytes_per_step")},
    }
    return out


def parse_prof_log(path: Path) -> dict[str, float]:
    """Read the last DS4_PROF 'GPU per window' line and return the measured role times."""
    pat = re.compile(r"GPU per window \(DS4_PROF\): ([\d.]+) ms .*? - between layers ([\d.]+), "
                     r"attention ([\d.]+), routing \+ shared expert ([\d.]+), experts gate/up ([\d.]+), "
                     r"waiting for the CPU lane ([\d.]+), down \+ post ([\d.]+)")
    found = None
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        m = pat.search(line)
        if m:
            found = [float(x) for x in m.groups()]
    if not found:
        return {}
    total, between, attention, routing_shared, gate_up, wait_cpu, down_post = found
    return {
        "total_ms": total,
        "routed_expert": gate_up + wait_cpu + down_post,
        "shared_expert": routing_shared,   # includes routing (not separable)
        "attention": attention,
        "other": between,
        "prof_stages": {"between": between, "attention": attention,
                        "routing_shared": routing_shared, "gate_up": gate_up,
                        "wait_cpu": wait_cpu, "down_post": down_post},
    }


def floor_ms(bytes_: float | None, rates: dict[str, Any], role: str,
             cpu_share: float = 0.0) -> tuple[float | None, str]:
    """One-row floor: bytes/stream + launch (CPU split: max(stream, ops/compute)+sync)."""
    if bytes_ is None:
        return None, "estimated"
    launch = float(rates.get("launch_ms", 0.0) or 0.0)

    def stream(key: str) -> tuple[float | None, str]:
        v = rates.get(key)
        if v is None:
            return None, "estimated"
        if isinstance(v, dict):
            return float(v["value_gbps"]) * GB, v.get("source", "estimated")
        src = "measured" if key in (rates.get("measured") or []) else "estimated"
        return float(v) * GB, src

    def floor_b(bs: float, rate_bps: float | None) -> float | None:
        return None if (rate_bps is None or rate_bps <= 0) else bs / rate_bps * 1e3

    if role == "routed_expert" and cpu_share > 0:
        vram_b, cpu_b = bytes_ * (1.0 - cpu_share), bytes_ * cpu_share
        vr, vs = stream("vram_stream_gbps")
        cr, cs = stream("cpu_stream_gbps")
        vf, cf = floor_b(vram_b, vr), floor_b(cpu_b, cr)
        sources = [vs, cs]
        ops = rates.get("cpu_ops_per_byte")
        comp_rate = rates.get("cpu_compute_gops")
        if isinstance(comp_rate, dict):
            cps, csrc = float(comp_rate["value_gbps"]) * GB, comp_rate.get("source", "estimated")
        elif comp_rate is not None:
            cps = float(comp_rate) * GB
            csrc = "measured" if "cpu_compute_gops" in (rates.get("measured") or []) else "estimated"
        else:
            cps, csrc = None, "estimated"
        sources.append(csrc)
        if cf is not None and ops is not None and cps is not None and cps > 0:
            cf = max(cf, cpu_b * float(ops) / cps * 1e3 + float(rates.get("cpu_sync_ms", 0.0) or 0.0))
        if vf is None and cf is None:
            return None, "estimated"
        return (vf or 0.0) + (cf or 0.0) + launch, ("measured" if all(x == "measured" for x in sources) else "estimated")
    r, src = stream(f"{role}_stream_gbps")
    if r is None:
        r, src = stream("vram_stream_gbps")
    f = floor_b(bytes_, r)
    return (f + launch, src) if f is not None else (None, "estimated")

def build_report(tensors: list[dict[str, Any]], ds4: dict[str, str], rates: dict[str, Any],
                 measured: dict[str, Any], cpu_share: float = 0.0,
                 decode_ms: float | None = None) -> dict[str, Any]:
    extra = rates.get("extra") if isinstance(rates.get("extra"), dict) else {}
    bytes_roles = bytes_by_role(tensors, ds4, extra)
    role_bytes = bytes_roles["roles"]
    extra_kv = extra.get("kv_bytes_per_step")
    extra_act = extra.get("activation_bytes_per_step")
    roles_out = []
    measured_sum = 0.0
    for role in ROLES:
        b = role_bytes.get(role)
        m = measured.get("roles", {}).get(role) if isinstance(measured.get("roles"), dict) else None
        if m is None and role in measured and isinstance(measured.get(role), (int, float)):
            m = measured[role]
        f, src = floor_ms(b, rates, role, cpu_share if role == "routed_expert" else 0.0)
        gap = round(f - m, 4) if (m is not None and f is not None) else None
        meas_num = isinstance(m, (int, float)) and not isinstance(m, bool)
        if meas_num:
            measured_sum += float(m)
        # priority requires measured time + floor + measured rates
        prio = None
        if meas_num and f is not None and src == "measured":
            prio = round(float(gap if gap is not None else 0.0) * float(m), 4)
        roles_out.append({
            "role": role,
            "quant_class": quant_class(tensors, role),
            "backend": "cpu" if (role == "routed_expert" and cpu_share >= 1.0) else "cuda",
            "bytes_per_step": None if b is None else round(float(b), 1),
            "measured_ms": round(float(m), 4) if meas_num else None,
            "floor_ms": None if f is None else round(float(f), 4),
            "gap_ms": gap,
            "share_of_step": None,  # filled below
            "priority": prio,
            "rate_source": src,
            "uncertainty": "bytes=pack metadata; measured=DS4_PROF" if meas_num else "measured n/a",
            "note": ROLE_NOTES[role],
        })
    total = decode_ms if isinstance(decode_ms, (int, float)) else (measured_sum or None)
    residual = round(float(total) - measured_sum, 4) if isinstance(total, (int, float)) else None
    for row in roles_out:
        m = row["measured_ms"]
        row["share_of_step"] = round(m / total, 4) if (m is not None and total and total > 0) else None
    return {
        "schema_version": SCHEMA_VERSION,
        "roles": roles_out,
        "total_ms": round(float(total), 4) if isinstance(total, (int, float)) else None,
        "measured_sum_ms": round(measured_sum, 4),
        "residual_ms": residual,
        "residual_share": round(residual / total, 4) if (residual is not None and total and total > 0) else None,
        "extra": {"kv_bytes_per_step": extra_kv, "activation_bytes_per_step": extra_act,
                  "engram_table_bytes": bytes_roles["engram_table_bytes"]},
        "rate_provenance": {k: ("measured" if k in (rates.get("measured") or []) or
                                (isinstance(v, dict) and v.get("source") == "measured") else "estimated")
                            for k, v in rates.items() if k not in ("measured", "extra")},
        "inputs": {"tensors": len(tensors), "ds4_keys": sorted(ds4.keys())},
    }


def render_md(rep: dict[str, Any]) -> str:
    lines = ["# DS4 decode-floor report", "",
             "Schema version %d; residual = total - sum(measured roles).  "
             "**Estimated rates never enter priority.**" % rep["schema_version"], "",
             "| role | quant | backend | bytes/step | measured ms | floor ms | gap ms | share | priority | rate |",
             "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |"]
    def fmt(x, nd=2):
        return "n/a" if x is None else (f"{x:.{nd}f}" if isinstance(x, (int, float)) else str(x))
    for r in rep["roles"]:
        lines.append("| %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
            r["role"], r["quant_class"], r["backend"], fmt(r["bytes_per_step"], 0),
            fmt(r["measured_ms"], 3), fmt(r["floor_ms"], 3), fmt(r["gap_ms"], 3),
            fmt(r["share_of_step"], 3), fmt(r["priority"], 3), r["rate_source"]))
    lines += ["", "total_ms: %s; measured_sum_ms: %s; residual_ms: %s; residual_share: %s" % (
        fmt(rep["total_ms"], 3), fmt(rep["measured_sum_ms"], 3),
        fmt(rep["residual_ms"], 3), fmt(rep["residual_share"], 3))]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--pack", help="pack directory holding tensors.txt and ds4.txt")
    ap.add_argument("--tensors", help="tensors.txt (default: <pack>/tensors.txt)")
    ap.add_argument("--ds4", help="ds4.txt (default: <pack>/ds4.txt)")
    ap.add_argument("--rates", help="JSON rates/metrics (see docs below)")
    ap.add_argument("--prof-log", help="engine log containing a DS4_PROF 'GPU per window' line")
    ap.add_argument("--metrics", help="JSON measured times {decode_ms, roles:{role:ms}}")
    ap.add_argument("--decode-ms", type=float, help="measured decode window ms (e.g. DONE decode_ms)")
    ap.add_argument("--cpu-share", type=float, default=0.0,
                    help="fraction of routed-expert bytes on the CPU lane (0..1)")
    ap.add_argument("--out", default="review/floor_report",
                    help="output prefix (default review/floor_report; .json and .md written)")
    a = ap.parse_args(argv)
    if not (0.0 <= a.cpu_share <= 1.0):
        ap.error("--cpu-share must be in 0..1")
    pack = Path(a.pack) if a.pack else None
    tpath = Path(a.tensors) if a.tensors else (pack / "tensors.txt" if pack else None)
    dpath = Path(a.ds4) if a.ds4 else (pack / "ds4.txt" if pack else None)
    if not tpath or not tpath.exists() or not dpath or not dpath.exists():
        ap.error("need --pack with tensors.txt+ds4.txt, or --tensors/--ds4")
    tensors = read_tensors(tpath)
    ds4 = read_ds4(dpath)
    rates: dict[str, Any] = json.loads(Path(a.rates).read_text()) if a.rates else {}
    measured: dict[str, Any] = {}
    if a.prof_log:
        measured = parse_prof_log(Path(a.prof_log))
        if not measured:
            print("floor_report: no DS4_PROF 'GPU per window' line found", file=sys.stderr)
    if a.metrics:
        m = json.loads(Path(a.metrics).read_text())
        measured.update({k: v for k, v in m.items() if k != "roles"})
        if isinstance(m.get("roles"), dict):
            measured.setdefault("roles", {}).update(m["roles"])
    decode_ms = a.decode_ms if a.decode_ms is not None else measured.get("decode_ms", measured.get("total_ms"))
    rep = build_report(tensors, ds4, rates, measured, a.cpu_share, decode_ms)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    json_path = out.parent / (out.name + ".json")
    md_path = out.parent / (out.name + ".md")
    json_path.write_text(json.dumps(rep, ensure_ascii=False, indent=1, sort_keys=True) + "\n")
    md_path.write_text(render_md(rep))
    print(render_md(rep), end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
