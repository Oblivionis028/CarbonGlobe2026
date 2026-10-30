"""Known-initial-state features only; no future labels enter this module."""
from __future__ import annotations
import numpy as np
import lightgbm as lgb

AGES = np.array([1, 10, 20, 30, 50, 70, 100, 150, 200, 250, 300, 350, 400, 450, 500])
WIDTHS = {'F0': 446, 'F1': 521, 'F2': 549, 'F3': 549}


def interpolation_indices(years):
    """Natural-log-age interpolation, holding nearest boundary outside range."""
    query = np.clip(AGES.astype('float64') + years, AGES[0], AGES[-1])
    high = np.searchsorted(AGES, query, side='right').clip(1, len(AGES)-1)
    low = high - 1
    weight = (np.log(query)-np.log(AGES[low])) / (np.log(AGES[high])-np.log(AGES[low]))
    return low, high, weight


INTERPOLATION = {years: interpolation_indices(years) for years in (20, 40)}


def make_features(base, initial, rows, scheme):
    rows = np.asarray(rows, dtype='int64')
    scalar = rows.ndim == 0
    rows = rows.reshape(-1)
    if scheme not in WIDTHS or len(base) != len(initial)*15 or initial.shape[1:] != (15, 7):
        raise ValueError('Feature scheme or site/age alignment is invalid')
    sites, age_index = rows//15, rows % 15
    result = np.empty((len(rows), WIDTHS[scheme]), dtype='float64')
    result[:, :416] = base[rows]
    if scheme == 'F0':
        result[:, 416:431] = initial[sites, :, 0]
        result[:, 431:446] = initial[sites, :, 1]
    else:
        result[:, 416:521] = initial[sites].reshape(-1, 105)
        if scheme in ('F2', 'F3'):
            own = np.asarray(initial[sites, age_index], dtype='float64')
            references = []
            for years in (20, 40):
                low, high, weight = INTERPOLATION[years]
                left = np.asarray(initial[sites, low[age_index]], dtype='float64')
                right = np.asarray(initial[sites, high[age_index]], dtype='float64')
                references.append(left+(right-left)*weight[age_index, None])
            result[:, 521:528], result[:, 528:535] = references
            result[:, 535:542] = references[0]-own
            result[:, 542:549] = references[1]-own
    if not np.isfinite(result).all():
        raise ValueError('Nonfinite model input')
    return result[0] if scalar else result


class InitialSequence(lgb.Sequence):
    batch_size = 4096

    def __init__(self, base, initial, scheme, age_index=None):
        self.base, self.initial, self.scheme = base, initial, scheme
        self.age_index = age_index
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
