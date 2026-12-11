import copy
import unittest
from pathlib import Path

from temer.config import load_config, validate_config

CONFIG_ROOT = Path(__file__).resolve().parents[1] / "configs" / "mpe2"


class ConfigTest(unittest.TestCase):
    def test_all_released_configs_are_valid(self):
        paths = sorted(CONFIG_ROOT.glob("*/*.yaml"))
        self.assertEqual(len(paths), 8)
        for path in paths:
            config = load_config(path)
            self.assertEqual(config["algorithm"], path.stem)

    def test_unknown_and_missing_keys_are_rejected(self):
        config = load_config(CONFIG_ROOT / "simple_spread" / "temer.yaml")
        with_unknown = copy.deepcopy(config)
        with_unknown["mappo"]["ema_decay"] = 0.99
        with self.assertRaisesRegex(ValueError, "unknown keys"):
            validate_config(with_unknown)
        without_alpha = copy.deepcopy(config)
        del without_alpha["training"]["guidance_alpha"]
        with self.assertRaisesRegex(ValueError, "missing keys"):
            validate_config(without_alpha)

    def test_mappo_rejects_discriminator_section(self):
        mappo = load_config(CONFIG_ROOT / "simple_spread" / "mappo.yaml")
        mappo["discriminator"] = copy.deepcopy(load_config(CONFIG_ROOT / "simple_spread" / "temer.yaml")["discriminator"])
        with self.assertRaisesRegex(ValueError, "unknown keys"):
            validate_config(mappo)


if __name__ == "__main__":
    unittest.main()
