import numpy as np
import unittest
import tempfile
from pathlib import Path

from rul.data import Standardizer, build_windows, read_cmapss, sensor_features, split_engines


def make_engine(length, engine_id=1):
    rows = np.zeros((length, 26), dtype=np.float32)
    rows[:, 0] = engine_id
    rows[:, 1] = np.arange(1, length + 1)
    rows[:, 2:] = np.arange(length)[:, None]
    return rows


class DataPipelineTests(unittest.TestCase):
  def test_sensor_selection_has_15_sensor_columns(self):
    rows = make_engine(3)
    self.assertEqual(sensor_features(rows).shape, (3, 15))
    self.assertEqual(sensor_features(rows)[0, 0], rows[0, 6])

  def test_standardizer_constant_columns_are_safe(self):
    scaler = Standardizer().fit([np.ones((4, 2), dtype=np.float32)])
    self.assertTrue(np.isfinite(scaler.transform(np.ones((1, 2)))).all())
    self.assertEqual(scaler.transform(np.ones((1, 2))).tolist(), [[0.0, 0.0]])

  def test_windows_right_align_short_sequences_and_cap_rul(self):
    engine = make_engine(3)
    scaler = Standardizer().fit([sensor_features(engine)])
    x, y = build_windows({1: engine}, scaler, window_size=4, max_rul=1)
    self.assertEqual(x.shape, (3, 4, 15))
    self.assertEqual(y.tolist(), [1.0, 1.0, 0.0])
    self.assertTrue(np.array_equal(x[0, 0], x[0, 1]))

  def test_split_is_by_engine_and_requires_two_engines(self):
    engines = {i: make_engine(2, i) for i in range(5)}
    train, val = split_engines(engines, seed=3)
    self.assertTrue(set(train).isdisjoint(val))
    self.assertEqual(set(train) | set(val), set(engines))
    with self.assertRaises(ValueError):
      split_engines({1: make_engine(2)})

  def test_reader_sorts_cycles_and_rejects_bad_column_count(self):
    row_a = "1 2 " + " ".join(["0"] * 24)
    row_b = "1 1 " + " ".join(["0"] * 24)
    with tempfile.TemporaryDirectory() as directory:
      path = Path(directory) / "train.txt"
      path.write_text(row_a + "\n" + row_b + "\n")
      self.assertEqual(read_cmapss(path)[1][:, 1].tolist(), [1.0, 2.0])
      path.write_text("1 2 3\n")
      with self.assertRaisesRegex(ValueError, "Expected 26 columns"):
        read_cmapss(path)
