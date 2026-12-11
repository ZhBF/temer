import unittest

import torch

from temer.imitation.discriminator import guidance_reward_from_logits
from temer.training.session import SessionConfig


class GuidanceRewardTest(unittest.TestCase):
    def test_reward_is_bounded_and_zero_centered(self):
        logits = torch.tensor([-50.0, -1.0, 0.0, 1.0, 50.0])
        rewards = guidance_reward_from_logits(logits)
        self.assertTrue(torch.all(rewards >= -1.0) and torch.all(rewards <= 1.0))
        self.assertEqual(float(rewards[2]), 0.0)
        self.assertTrue(torch.all(rewards[1:] >= rewards[:-1]))

    def test_horizon_normalization_sums_to_one(self):
        # eta_H * sum_{k<H} gamma^k = 1 (paper, horizon normalization).
        for gamma in (0.99, 0.997):
            for horizon in (25, 100, 1000):
                eta = SessionConfig(rollout_horizon=100, gamma=gamma, gae_lambda=0.95).horizon_normalization(horizon)
                self.assertAlmostEqual(eta * sum(gamma**k for k in range(horizon)), 1.0, places=9)


if __name__ == "__main__":
    unittest.main()
