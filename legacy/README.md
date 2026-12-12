# Legacy: the original exercise code

This folder is the unmodified starting point from
[05-great-offline-wrong-in-production](https://github.com/kashif-se/data-problems-from-the-field/tree/main/05-great-offline-wrong-in-production)
by kashif-se. It is kept so the failure can be reproduced for the before/after comparison.
Nothing in the production project imports from here.

```bash
cd legacy
../.venv/bin/python train.py        # test AUC 0.837, promoted
../.venv/bin/python -m pytest       # the three original tests pass. That was the point.
../.venv/bin/python check_live.py   # live AUC 0.549
```

The bugs, in brief: `features.py` leaks each delivery's own outcome into `driver_late_rate`,
`train.py` uses a shuffled split and a fixed threshold, and `serve.py` rebuilds features by hand
with the UTC hour and a 0.0 default for unknown drivers. See `../docs/diagnosis.md`.
