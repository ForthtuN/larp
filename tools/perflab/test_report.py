import unittest
from report import summarize


class ReportTests(unittest.TestCase):
    def test_feed_break_even(self):
        rows = {}
        for sample in range(8):
            for arm, ns, copies in [('baseline', 100000, 1000), ('candidate', 120000, 200)]:
                rows[arm, sample] = dict(case='feed_mock_test', arm=arm, sample=sample, ns=ns, copies=copies)
        result, = summarize({'feed_mock_test': rows})
        self.assertEqual(result['feed_tradeoff']['copies_saved'], 800)
        self.assertEqual(result['feed_tradeoff']['break_even_ns_per_saved_copy'], 25)
        for sample in range(8):
            rows['candidate', sample]['copies'] = 1000
        result, = summarize({'feed_mock_test': rows})
        self.assertIsNone(result['feed_tradeoff']['break_even_ns_per_saved_copy'])

    def test_reject_unpaired(self):
        with self.assertRaises(ValueError):
            summarize({'test': {('baseline', 0): {'ns': 1}, ('candidate', 1): {'ns': 1}}})

    def test_reject_insufficient_pairs(self):
        with self.assertRaises(ValueError):
            summarize({'test': {('baseline', 0): {'ns': 1}, ('candidate', 0): {'ns': 1}}})


if __name__ == '__main__':
    unittest.main()
