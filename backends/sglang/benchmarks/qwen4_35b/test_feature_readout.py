import unittest

import torch
from feature_readout import select


class FeatureReadoutTests(unittest.TestCase):
    def test_abstention_threshold_token_zero_and_invalid_rows(self):
        scores = torch.tensor(
            [[4, 2.5, 0], [0, 2, 2], [0, 2, 0.501], [8, 2, -torch.inf]]
        )
        token, margin = select(scores, torch.tensor([0, 9, 3]))
        self.assertEqual(token.tolist(), [0, -1, -1, -1])
        self.assertEqual(margin[:2].tolist(), [1.5, 0])
