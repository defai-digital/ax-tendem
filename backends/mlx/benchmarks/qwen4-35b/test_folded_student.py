import unittest

import numpy as np
import torch
from folded_student import folded_rows
from folded_student_eval import token_ids
from folded_student_live import launches


class FoldedStudentTests(unittest.TestCase):
    def test_exact_arm_name_in_mirrored_launches(self):
        files = [
            "10-short.json",
            "1-adapted-short.json",
            "5-short.json",
            "plan.json",
            "8-adapted-short.json",
        ]
        self.assertEqual(launches(files, "short"), ["5-short.json", "10-short.json"])
        with self.assertRaises(ValueError):
            launches(files, "full")

    def test_affine_composition_retains_bias_and_sorted_mapping(self):
        head = torch.tensor([[1, 2], [3, 4], [0, 1]])
        decoder = torch.tensor([[1, 0], [1, 1]])
        bias = torch.tensor([1, -1])
        z = torch.tensor([[2, 3]])
        weights, offsets = folded_rows(head, decoder, bias)
        torch.testing.assert_close(
            z.float() @ weights.float().T + offsets,
            ((z @ decoder + bias) @ head.T).float(),
        )
        self.assertEqual(
            token_ids(np.array([0, 1]), np.array([3, 104])).tolist(), [3, 104]
        )

    def test_nonfinite_and_undefined_id(self):
        with self.assertRaises(ValueError):
            folded_rows(
                torch.tensor([[float("nan")]]), torch.ones(1, 1), torch.zeros(1)
            )
        with self.assertRaises(ValueError):
            token_ids(np.array([248077]), None)
