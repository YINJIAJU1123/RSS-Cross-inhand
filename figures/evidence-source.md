# Four-command training telemetry

The chart uses a read-only snapshot of the active v7 six-hand run taken on 24 November 2026. The retained segment is the resumed process (training log labels 500 through 689, inclusive), with seed 42, one A100, 16,384 environments, 16 rollout steps, and 16 minibatches. The four reset-mode probabilities are each 0.25. At each reset an axis command can take either sign. This segment contains 49,807,360 additional training transitions. The horizontal axis is the iteration printed by the trainer. It includes the resumed checkpoint label and makes no assumption about pre-resume step counts.

The input was the resumed train.log under sixhand-v7-4mode-a100-32768x20000-20261124. The earlier two-rank phase has its own log and is excluded. effective.json records one rank in this segment, although the run directory retains the earlier two-rank environment count in its name. To check attribution to commit d7fd836a0eb6770aa2aa11e0256a33b165d6158e, the five core files from the running process's source directory were byte-hashed and compared with the pinned release.

| File in six_hand/ | SHA-256 in both copies |
| --- | --- |
| config.py | 9c9be2671a0d8fc03b1072824cfa1c8368496ea0b78bc1e2bd259acd613197d4 |
| env.py | d80004fb6efb35cb819c3ce6ebb4a358d3be421c518439e9c26b99a74192b8b5 |
| models.py | 62f52390588a310d402078874544f3bca0944c49285269759d47598323ab9bdb |
| roles.py | a67bc5d8fbb785e49bd3dd556460ac5ac8a01f122c9fb43ab872c8703afe86ff |
| train.py | aaa003fee06ca9a347dc3f392fb7fe1664d92a770b652384b29550d45bea2743 |

**Metric definition.** The worker accumulates reached targets per environment. At episode resets, it computes the mean count for each mode among the environments ending in that mode, and updates the mode's exponential moving average. The trainer aggregates the logged per-hand values equally. Panel a takes nonoverlapping 10-update means of the resulting telemetry. Panel b takes 20-update means of the per-hand values across iterations 670–689. These are stochastic training observations, not estimates from a frozen checkpoint or repeated independent runs. Random 3D goals resample on reaching their angular tolerance. Sustained holding is a separate endpoint.

The shipped checkpoint in the pinned branch belongs to v6 (iteration 3300, 756-dimensional observation). Its identity is independent of these v7 logs. The schema in validation/six_hand_policy.json describes an earlier one-update plumbing test. The bundled legacy playback/evaluation CLI alone cannot substantiate a four-command deterministic evaluation for this figure.

**Reproduction.** In this directory run the following commands. Regenerating the CSV from a private input log is optional. The distributed CSV already contains all logged scalar inputs used for the plots. Rendering uses NumPy, Matplotlib, pdflatex and pdftoppm.

```sh
python make_evidence.py
python make_evidence.py --log /path/to/resumed/train.log
sha256sum evidence-training.csv
```

The expected CSV digest is c35da1981c50fcdc77120d39ee408a739b5bcb4f0a439239f1e8d622e53b0647.
