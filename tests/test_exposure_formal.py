"""Protect launch admission and the retained completion positions, without GPU."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from experiments.exposure_evidence.common import write
from experiments.exposure_evidence.formal import budget_ticket
from experiments.exposure_evidence.scoring_batch import completion_window


class FormalAdmissionTests(unittest.TestCase):
    def budget(self, root, enabled=True, seconds=3600):
        (root / 'scheduler').mkdir()
        write(root / 'scheduler/formal_budget.json', {
            'approved_total_gpu_hours': 60, 'spent_before_formal_gpu_hours': .6452777777777777,
            'reservations': [{'ticket': 'reference', 'code_commit': 'fixed', 'ceiling_seconds': seconds, 'enabled': enabled}]})

    @patch('experiments.exposure_evidence.formal.code_pin', return_value='fixed')
    def test_second_launch_cannot_reuse_ticket(self, _):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder); self.budget(root)
            budget_ticket(root, 'reference', '1')
            with self.assertRaisesRegex(RuntimeError, 'already consumed'):
                budget_ticket(root, 'reference', '2')

    @patch('experiments.exposure_evidence.formal.code_pin', return_value='fixed')
    def test_unreleased_matrix_cannot_start(self, _):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder); self.budget(root, enabled=False)
            with self.assertRaisesRegex(RuntimeError, 'not been released'):
                budget_ticket(root, 'reference', '1')

    @patch('experiments.exposure_evidence.formal.code_pin', return_value='fixed')
    def test_cap_includes_spent_and_reserved_dependent_jobs(self, _):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder); self.budget(root, seconds=60 * 3600)
            with self.assertRaisesRegex(RuntimeError, 'exceeds'):
                budget_ticket(root, 'reference', '1')

    def test_mixed_completion_lengths_keep_first_and_end_tokens(self):
        for width in (8, 20, 100):
            for length in range(4, width + 1):
                for count in (1, 2, 3):
                    boundary = length - count
                    offset, actual = completion_window(length, boundary, width, 5)
                    self.assertEqual(actual, count)
                    self.assertEqual(width - 5 + offset, width - length + boundary - 1)
                    self.assertEqual(width - 5 + offset + actual - 1, width - 2)


if __name__ == '__main__':
    unittest.main()
