import unittest

import torch

from ethrc_rl_stack.policies import FlowMatchingPolicy


class TestFlowMatchingPolicy(unittest.TestCase):
    def test_forward_and_loss(self):
        policy = FlowMatchingPolicy(
            action_keys=["a0", "a1", "a2"],
            state_dim=5,
            image_keys=["cam"],
            action_horizon=4,
            pretrained=False,
            freeze_encoders=False,
        )
        batch = {
            "state": torch.randn(2, 5),
            "cam": torch.randint(0, 255, (2, 64, 64, 3), dtype=torch.uint8),
            "action": torch.randn(2, 4, 3),
        }
        outputs = policy(batch)
        loss = policy.compute_loss(batch, outputs)
        self.assertEqual(tuple(outputs["pred_v"].shape), (2, 4, 3))
        self.assertTrue(torch.isfinite(loss))

    def test_act_and_reset(self):
        policy = FlowMatchingPolicy(
            action_keys=["a0", "a1"],
            state_keys=["s0", "s1", "s2"],
            image_keys=["cam"],
            action_horizon=3,
            inference_steps=2,
            pretrained=False,
        )
        obs = {
            "s0": 0.1,
            "s1": 0.2,
            "s2": 0.3,
            "cam": torch.randint(0, 255, (64, 64, 3), dtype=torch.uint8),
        }
        action = policy.act(obs)
        self.assertEqual(set(action), {"a0", "a1"})
        self.assertEqual(len(policy._action_queue), 2)
        policy.reset()
        self.assertEqual(len(policy._action_queue), 0)
