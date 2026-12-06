import unittest

import torch
from hard_negative_readout import TEMPERATURE
from toolcall_vocabulary import added_ids, deploy_rows, extend


class ToolcallVocabularyTests(unittest.TestCase):
    def test_extension_requires_two_distinct_training_requests(self):
        train = {
            "schedules": [(6, [0] * 5), (6, [0] * 5)],
            "gold": torch.tensor([111, 111, 3, 2, 248046, 22, 3, 2, 248046, 22]),
        }
        self.assertEqual(added_ids(train, {2}), [3])

    def test_frozen_rows_and_bias_are_attached_to_their_ids(self):
        old = torch.tensor([1, 7])
        original = {
            "rows": torch.tensor([[2.0, 3.0], [0.5, 1.5]]).bfloat16(),
            "bias": torch.tensor([0.5, -2.0]),
        }
        w = torch.tensor([[0.13, 0.75], [1.11, 0.125]])
        bias = torch.tensor([1.25, 2.6])
        center = torch.tensor([3.0, -7.0])
        scale = torch.tensor([0.75, 4.25])
        rows, intercept = deploy_rows(w, bias, center, scale)
        ids, head = extend(original, old, rows, intercept, [10, 4], 16)
        self.assertEqual(ids.tolist(), [1, 4, 7, 10])
        for k, values in original.items():
            self.assertTrue(torch.equal(head[k][[0, 2]], values))
        for z in (center, center + torch.tensor([1.25, 0.75])):
            got = head["rows"][[3, 1]].float() @ z + head["bias"][[3, 1]]
            ideal = TEMPERATURE * (w @ ((z - center) / scale) + bias) + 16
            bound = (rows.float() - TEMPERATURE * w / scale).abs() @ (
                z - center
            ).abs() + 1e-4
            self.assertTrue(((got - ideal).abs() <= bound).all())


if __name__ == "__main__":
    unittest.main()
