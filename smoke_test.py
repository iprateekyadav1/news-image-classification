"""
Smoke test — verifies the full pipeline (CNN → BiLSTM → DistilBERT) runs
end-to-end without crashes.

Runs 1 epoch on a small data subset:
    CNN          : 10% of CIFAR-10
    BiLSTM       : 10% of AG News
    DistilBERT   :  1% of AG News (CPU-safe; even 1% = ~37 batches @ batch=32)

Usage:
    python smoke_test.py
"""
from __future__ import annotations

import copy
import os
import sys
import traceback
from datetime import datetime

from train import load_config, run_cnn_training, run_rnn_training, run_transformer_training, set_seed

_SEP = "=" * 64


def main() -> None:
    cfg = load_config()

    # ── Override for smoke test ──────────────────────────────────────────
    cfg = copy.deepcopy(cfg)
    cfg["cnn"]["num_epochs"]         = 1
    cfg["rnn"]["num_epochs"]         = 1
    cfg["transformer"]["num_epochs"] = 1
    cfg["data"]["num_workers"]       = 0   # essential on Windows

    set_seed(cfg["seed"])
    os.makedirs(cfg["checkpoints"]["dir"], exist_ok=True)
    os.makedirs(cfg["logs"]["dir"],        exist_ok=True)

    log_path = os.path.join(cfg["logs"]["dir"], "smoke_test_log.txt")
    results  = {}

    print(_SEP)
    print("SMOKE TEST  —  1 epoch · reduced dataset")
    print(f"Started : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(_SEP)

    with open(log_path, "w") as log_f:
        log_f.write(f"# Smoke Test Log\n# {datetime.now()}\n\n")

        # ── [1/3] CNN ────────────────────────────────────────────────────
        print("\n[1/3] CNN + CIFAR-10  (10% data, 1 epoch)")
        try:
            run_cnn_training(cfg, log_f=log_f, subset_fraction=0.10)
            results["CNN"] = "PASSED"
            print("      CNN : PASSED")
        except Exception:
            results["CNN"] = "FAILED"
            err = traceback.format_exc()
            print(f"      CNN : FAILED\n{err}")
            log_f.write(f"\nCNN FAILED:\n{err}\n")

        # ── [2/3] BiLSTM ─────────────────────────────────────────────────
        print("\n[2/3] BiLSTM + AG News  (10% data, 1 epoch)")
        try:
            run_rnn_training(cfg, log_f=log_f, subset_fraction=0.10)
            results["BiLSTM"] = "PASSED"
            print("      BiLSTM : PASSED")
        except Exception:
            results["BiLSTM"] = "FAILED"
            err = traceback.format_exc()
            print(f"      BiLSTM : FAILED\n{err}")
            log_f.write(f"\nBiLSTM FAILED:\n{err}\n")

        # ── [3/3] DistilBERT ──────────────────────────────────────────────
        print("\n[3/3] DistilBERT + AG News  (1% data, 1 epoch  -- CPU-safe size)")
        try:
            run_transformer_training(cfg, log_f=log_f, subset_fraction=0.01)
            results["DistilBERT"] = "PASSED"
            print("      DistilBERT : PASSED")
        except Exception:
            results["DistilBERT"] = "FAILED"
            err = traceback.format_exc()
            print(f"      DistilBERT : FAILED\n{err}")
            log_f.write(f"\nDistilBERT FAILED:\n{err}\n")

    # ── Summary ──────────────────────────────────────────────────────────
    print(f"\n{_SEP}")
    all_passed = all(v == "PASSED" for v in results.values())
    for model, status in results.items():
        mark = "[OK]  " if status == "PASSED" else "[FAIL]"
        print(f"  {mark}  {model:12s}  {status}")
    print(_SEP)

    if all_passed:
        print("SMOKE TEST PASSED — full pipeline is functional")
        print("Run `python train.py` to start full training.")
    else:
        print("SMOKE TEST FAILED — see errors above and fix before full training.")
        sys.exit(1)

    print(f"Log saved: {log_path}")


if __name__ == "__main__":
    main()
