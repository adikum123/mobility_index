# scripts/debug — legacy

Scripts written while investigating why ANFIS training "stagnates" (loss flat across epochs).
Conclusion (final): it is structural — categorical inputs on MF peaks make premise gradients ≈ 0,
so only the least-squares consequent step learns. Nothing to fix.

* `debug_anfis.py`, `simple_loss_test.py`, `test_solutions.py`: model-state dumps, baseline vs
  trained loss, hyper-parameter trials. They use a `sys.path` hack; may be out of date with the
  current `ANFIS` signature.
* `diagnose_lse.py` passes `input_jitter=0.03`, which `ANFIS` no longer accepts → fails.

Do not extend these; put new diagnostics in `scripts/q1/` using `common.py`.
