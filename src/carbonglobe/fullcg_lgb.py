"""LightGBM range reads keep the dense float feature matrix on disk."""
from pathlib import Path
import numpy as np
import lightgbm as lgb


class MappedSequence(lgb.Sequence):
    def __init__(self, path, batch_size=4096):
        self.array = np.load(Path(path), mmap_mode='r', allow_pickle=False)
        self.batch_size = batch_size
        self.largest_range = 0

    def __len__(self):
        return len(self.array)

    def close(self):
        self.array._mmap.close()

    def __getitem__(self, index):
        value = np.array(self.array[index], dtype=np.float64, order='C', copy=True)
        if value.ndim == 2:
            self.largest_range = max(self.largest_range, len(value))
        return value
