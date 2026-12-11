"""Compare the first two training updates of every released configuration (on CPU) with reference values.

The reference values were produced by the code that generated the paper's results, on CPU with the same
configuration and seed; this repository reproduces them bitwise on the authors' machine (docs/equivalence.md).
Floating-point results can differ slightly across CPUs and libraries, hence the tolerance. Takes a few minutes.
"""
import json
import math
import random
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from temer.config import load_config
from temer.factory import build_training_session

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = json.loads((Path(__file__).resolve().parent / "reference" / "mpe2_first_updates.json").read_text())
# On a second CPU the largest relative deviations were 5e-6 at update 1 and 1.3e-4 at update 2 (small differences in
# floating-point rounding grow over the 15 PPO epochs of an update); an implementation error gives far larger ones.
RELATIVE_TOLERANCE = 1e-3
ABSOLUTE_TOLERANCE = 1e-6


class ReferenceValuesTest(unittest.TestCase):
    def test_first_updates_match_reference(self):
        for name, expected_updates in sorted(REFERENCE["configs"].items()):
            task, algorithm = name.split("/")
            config = load_config(ROOT / "configs" / "mpe2" / task / f"{algorithm}.yaml")
            if algorithm == "temer" and not (ROOT / config["discriminator"]["demonstrations"]).is_file():
                print(f"skipping {name}: demonstration file not present (see data/README.md)")
                continue
            with self.subTest(config=name), tempfile.TemporaryDirectory() as output_dir:
                config.update(device="cpu", output_dir=output_dir)
                if algorithm == "temer":
                    config["discriminator"]["demonstrations"] = str(ROOT / config["discriminator"]["demonstrations"])
                seed = int(config["seed"])
                random.seed(seed)
                np.random.seed(seed)
                torch.manual_seed(seed)
                session = build_training_session(config, torch.device("cpu"))
                try:
                    for update, expected in enumerate(expected_updates, start=1):
                        metrics = session.train_update()
                        for key, value in expected.items():
                            self.assertTrue(
                                math.isclose(metrics[key], value, rel_tol=RELATIVE_TOLERANCE, abs_tol=ABSOLUTE_TOLERANCE),
                                f"{name} update {update} {key}: {metrics[key]!r} vs reference {value!r}",
                            )
                finally:
                    session.env.close()


if __name__ == "__main__":
    unittest.main()
