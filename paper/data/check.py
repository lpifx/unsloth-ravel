#!/usr/bin/env python3
"""Verify SHA-256 checksums and key headline numerical claims in the RAVEL Preprint v1.0.0.
Uses Python standard library only (zero third-party dependencies), following Folio (zenodo.25587950).
"""
import csv, hashlib, json
from pathlib import Path

DATA = Path(__file__).resolve().parent

def main() -> None:
    # 1. SHA-256 verification
    sums = (DATA / "SHA256SUMS").read_text(encoding="utf-8").strip().splitlines()
    for line in sums:
        expected, name = line.split("  ", 1)
        actual = hashlib.sha256((DATA / name).read_bytes()).hexdigest()
        assert actual == expected, f"Checksum mismatch for {name}: {actual} != {expected}"
    print(f"[OK] Verified {len(sums)} SHA-256 checksums in data/SHA256SUMS")

    # 2. Check 1.033B VRAM parity claims
    d1b = json.loads((DATA / "exp_1b_vram_parity.json").read_text(encoding="utf-8"))
    assert d1b["physical_params"] == 1033309953
    assert abs(d1b["train_to_infer_vram_ratio"] - 1.101) < 1e-3
    assert d1b["training_peak_mb"] < 2300.0 and d1b["fits_4gb"] is True
    assert d1b["losses"] == sorted(d1b["losses"], reverse=True), "Loss must decrease monotonically"
    print(f"[OK] 1.033B VRAM Parity: infer={d1b['inference_peak_mb']} MB, train={d1b['training_peak_mb']} MB ({d1b['train_to_infer_vram_ratio']}x)")

    # 3. Check 64k KV scaling claims
    with (DATA / "exp_kv_scaling_64k.csv").open(encoding="utf-8") as f:
        kv = list(csv.DictReader(f))
    r64 = [r for r in kv if int(r["context_len"]) == 65536][0]
    assert abs(float(r64["ledger_reduction_x"]) - 28.909) < 0.05
    assert abs(float(r64["folio_reduction_x"]) - 204.8) < 0.1
    print(f"[OK] 64k KV Scaling: Ledger={r64['ledger_reduction_x']}x, Folio GPU={r64['folio_reduction_x']}x")

    # 4. Check Honest Uncapped SAE steering claims
    sae = json.loads((DATA / "exp_sae_uncapped_steering.json").read_text(encoding="utf-8"))
    assert sae["sae"]["r2"] > 0.99
    assert sae["collapse_thresholds_alpha"]["dual_stream_ravel_uncapped"] == 1.0
    assert sae["collapse_thresholds_alpha"]["naive_linear"] == 0.5
    rows16 = {r["method"]: r for r in sae["rows"] if float(r["alpha"]) == 16.0}
    ratio_16 = rows16["naive_linear"]["heldout_ppl"] / rows16["dual_stream_ravel_uncapped"]["heldout_ppl"]
    assert ratio_16 > 100.0
    print(f"[OK] Honest Uncapped SAE Steering: R^2={sae['sae']['r2']}, Dual-Stream PPL reduction at alpha=16 is {ratio_16:.1f}x")
    print("ALL PAPER NUMERICAL CHECKS PASSED.")

if __name__ == "__main__":
    main()
