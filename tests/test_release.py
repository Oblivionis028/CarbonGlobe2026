from pathlib import Path
import sys
import unittest
import tempfile
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from carbonglobe.release import nonnegative_copy, verify_projection
from test_workflow import test_directory

class ReleaseTests(unittest.TestCase):
    def test_only_negative_values_change(self):
        with test_directory() as d:
            source, target = d / 'a.csv', d / 'b.csv'
            text = 'id,height,agb\na,-2.5,1.2300\nb,0.00,-0.001\nc,4e-03,8.001\n'
            source.write_text(text, encoding='utf-8')
            result = nonnegative_copy(source, target)
            self.assertEqual(result['changed_count'], [1, 1])
            self.assertEqual(source.read_text(), text)
            self.assertIn('a,0,1.2300', target.read_text())
            self.assertIn('b,0.00,0', target.read_text())
            self.assertTrue(verify_projection(source, target)['only_negative_values_changed'])
            with self.assertRaises(FileExistsError):
                nonnegative_copy(source, target)

    def test_projection_detects_positive_value_or_scale_change(self):
        with test_directory() as d:
            a, b = d / 'a.csv', d / 'b.csv'
            a.write_text('id,height,agb\nx,2,3\n')
            b.write_text('id,height,agb\nx,0.2,3\n')
            with self.assertRaises(ValueError):
                verify_projection(a, b)
