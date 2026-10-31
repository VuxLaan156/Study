"""Regression checks for corpus chrF evaluation."""
import unittest
from test import score_chrf


class ChrfTests(unittest.TestCase):
    def test_identical_vietnamese(self):
        result = score_chrf(['Xin chào, Việt Nam!'], ['Xin chào, Việt Nam!'])
        self.assertAlmostEqual(result['chrf2'], 100.0)
        self.assertIn('nc:6|nw:0|space:no', result['signature'])

    def test_empty_prediction(self):
        self.assertEqual(score_chrf([''], ['Xin chào'])['chrf2'], 0.0)

    def test_alignment_required(self):
        for hypotheses, references in [([], []), (['a'], []), (['a'], ['a', 'b'])]:
            with self.assertRaises(ValueError):
                score_chrf(hypotheses, references)

    def test_corpus_aggregation(self):
        from sacrebleu.metrics import CHRF
        predictions = ['Xin chào Việt Nam', 'Tôi đi học hôm nay.']
        references = ['Xin chào Việt Nam', 'Hôm nay tôi đến trường.']
        expected = CHRF().corpus_score(predictions, [references]).score
        self.assertAlmostEqual(score_chrf(predictions, references)['chrf2'], expected)


if __name__ == '__main__':
    unittest.main()
