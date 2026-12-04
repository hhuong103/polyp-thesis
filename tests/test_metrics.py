import unittest
try:
    import numpy as np
    from src.metrics import assess_severity, scores, restore_mask
except ImportError:
    np = None


@unittest.skipIf(np is None, 'Install requirements/base.txt')
class BinaryMetrics(unittest.TestCase):
    def test_empty_and_full_conventions(self):
        empty = np.zeros((2, 3), dtype=bool)
        full = ~empty
        for pred, gold, expected in [(empty, empty, 1), (full, full, 1), (empty, full, 0), (full, empty, 0)]:
            self.assertEqual(scores(pred, gold)['dice'], expected)
            self.assertEqual(scores(pred, gold)['iou'], expected)

    def test_original_resolution_and_threshold_before_resize(self):
        probability = np.array([[.1, .6], [.9, .2]])
        expected = np.array([[0, 0, 1, 1], [0, 0, 1, 1], [1, 1, 0, 0], [1, 1, 0, 0]], dtype=bool)
        np.testing.assert_array_equal(restore_mask(probability, (4, 4), .5), expected)
        self.assertEqual(scores(expected, expected)['dice'], 1)

    def test_partial_overlap_and_shape_validation(self):
        value = scores(np.array([[1, 1, 0]]), np.array([[0, 1, 1]]))
        self.assertAlmostEqual(value['dice'], .5)
        self.assertAlmostEqual(value['iou'], 1 / 3)
        self.assertEqual(value['false_positive_pixels'], 1)
        self.assertEqual(value['false_negative_pixels'], 1)
        with self.assertRaises(ValueError):
            scores(np.zeros((2, 3)), np.zeros((1, 3)))

    def test_assess_severity_levels(self):
        empty = np.zeros((100, 100), dtype=bool)
        none_sev = assess_severity(empty)
        self.assertEqual(none_sev['level'], 'none')
        self.assertEqual(none_sev['binary_level'], 'none')
        self.assertEqual(none_sev['score'], 0.0)
        self.assertEqual(none_sev['lesion_count'], 0)

        mild_mask = np.zeros((100, 100), dtype=bool)
        mild_mask[40:55, 40:55] = True  # 2.25% area, compact square
        prob = np.full((100, 100), 0.85, dtype=np.float32)
        mild_sev = assess_severity(mild_mask, prob)
        self.assertEqual(mild_sev['level'], 'mild')
        self.assertEqual(mild_sev['binary_level'], 'mild')
        self.assertEqual(mild_sev['binary_label'], 'Mild')
        self.assertLess(mild_sev['score'], 40.0)
        self.assertEqual(mild_sev['lesion_count'], 1)
        self.assertAlmostEqual(mild_sev['mean_confidence'], 0.85, places=2)

        severe_mask = np.zeros((100, 100), dtype=bool)
        severe_mask[10:80, 10:75] = True  # 45.5% area
        severe_mask[82:95, 80:95] = True  # second lesion
        severe_sev = assess_severity(severe_mask, prob)
        self.assertEqual(severe_sev['level'], 'severe')
        self.assertEqual(severe_sev['binary_level'], 'severe')
        self.assertEqual(severe_sev['binary_label'], 'Severe')
        self.assertGreaterEqual(severe_sev['score'], 65.0)
        self.assertGreaterEqual(severe_sev['lesion_count'], 2)
