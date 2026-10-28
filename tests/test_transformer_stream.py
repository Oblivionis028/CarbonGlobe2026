from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'scripts/resilient_v2'))
from carbonglobe.transformer_stream import prefetch_one


class PrefetchOrder(unittest.TestCase):
    def test_order_is_preserved_and_each_item_is_read_once(self):
        seen = []
        def load(value):
            seen.append(value)
            return value, value * 15
        self.assertEqual(list(prefetch_one(range(11), load)), [(n, n * 15) for n in range(11)])
        self.assertEqual(seen, list(range(11)))

    def test_reader_exception_reaches_training(self):
        def load(value):
            if value == 3:
                raise ValueError('reader check error')
            return value
        iterator = prefetch_one(range(10), load)
        self.assertEqual([next(iterator) for _ in range(3)], [0, 1, 2])
        with self.assertRaisesRegex(ValueError, 'reader check error'):
            next(iterator)

    def test_empty_input_and_early_close(self):
        self.assertEqual(list(prefetch_one([], lambda n: n)), [])
        iterator = prefetch_one(range(20), lambda n: n)
        self.assertEqual(next(iterator), 0)
        iterator.close()
        with self.assertRaises(StopIteration):
            next(iterator)


if __name__ == '__main__':
    unittest.main()
