import unittest

from code_student import missed_positions
from code_student_quality import grade
from direct_features import EOS


class CodeStudentTests(unittest.TestCase):
    def test_copy_hit_skips_one_decision_and_copy_miss_is_excluded(self):
        trace = [
            (1, 0, 1, 1),
            (2, 0, None, None),
            (3, 0, 4, 1),
            (4, 5, None, None),
            (next(iter(EOS)), 0, None, None),
            (6, 0, None, None),
        ]
        self.assertEqual(missed_positions(7, trace), [3])

    def test_feature_hit_and_unselected_copy_bucket(self):
        trace = [(1, 1, None, None), (2, 0, None, None), (3, 0, 3, 0)]
        self.assertEqual(missed_positions(5, trace), [2])

    def test_grader_requires_reviewed_body_and_separates_format(self):
        examples = ["assert swap_numbers(3,4)==(4,3)"]
        body = "def swap_numbers(a,b):\n    return (b,a)"
        for text, raw in [(body, True), ("```python\n" + body + "\n```\nextra", False)]:
            q = grade(text, "swap_numbers", examples)
            self.assertEqual(q["passed"], [True])
            self.assertEqual(q["raw_function"], raw)
        self.assertFalse(
            grade("```python\n" + body, "swap_numbers", examples)["completed"]
        )
        self.assertFalse(
            grade(body.replace("(b,a)", "42"), "swap_numbers", examples)["reviewed"]
        )
