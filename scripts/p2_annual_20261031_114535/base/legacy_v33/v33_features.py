"""The missing 30-context-plus-age-reference cell of the input comparison."""
from __future__ import annotations
import numpy as np
import lightgbm as lgb
from v32_features import make_features as original_features, WIDTHS as OLD_WIDTHS, AGES

WIDTHS = {**OLD_WIDTHS, 'F4': 474}


def make_features(base, initial, rows, scheme):
    if scheme != 'F4':
        return original_features(base, initial, rows, scheme)
    old = original_features(base, initial, rows, 'F0')
    references = original_features(base, initial, rows, 'F2')[..., 521:549]
    return np.concatenate([old, references], axis=-1)


class InitialSequence(lgb.Sequence):
    batch_size = 4096

    def __init__(self, base, initial, scheme, age_index=None):
        self.base, self.initial, self.scheme, self.age_index = base, initial, scheme, age_index
        self.largest_read = 0

    def __len__(self):
        return len(self.base) if self.age_index is None else len(self.initial)

    def global_rows(self, local):
        return local if self.age_index is None else local*15+self.age_index

    def __getitem__(self, index):
        if isinstance(index, slice):
            index = np.arange(*index.indices(len(self)))
        index = np.asarray(index, dtype='int64')
        self.largest_read = max(self.largest_read, int(index.size))
        return make_features(self.base, self.initial, self.global_rows(index), self.scheme)
