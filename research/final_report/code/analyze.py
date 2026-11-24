"""Export aggregate diagnostics for the public CarbonGlobe research report."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


AGES = [1, 10, 20, 30, 50, 70, 100, 150, 200, 250, 300, 350, 400, 450, 500]
AGE_BANDS = [slice(0, 4), slice(4, 8), slice(8, 15)]
SCENARIOS = ("ssp126", "ssp585")
TARGETS = ("height", "agb")
MODELS = ("persistence", "trend", "fitted_trend")
SCALES = [10.90645, 3.39567]
BOOTSTRAP_SEED = 20261117
BOOTSTRAP_DRAWS = 2000


def output_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                    encoding="utf-8")


def fingerprint(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def historical_states(root):
    mask = np.load(root / "data_stats/mask2d.npy", mmap_mode="r", allow_pickle=False)
    if mask.shape != (360, 720):
        raise ValueError("Expected the global 0.5-degree CarbonGlobe grid")
    coords = np.argwhere(mask > 0)
    roles = mask[tuple(coords.T)]
    for index, tag in enumerate(("train", "val", "test"), 1):
        reported = np.loadtxt(root / f"{tag}.csv", dtype=np.int64, ndmin=1)
        np.testing.assert_array_equal(np.sort(reported), np.flatnonzero(roles == index))

    years = [10, 20, 30, 40]
    data = np.empty((len(coords), len(AGES), len(years), 2), dtype=np.float64)
    for col, age in enumerate(AGES):
        path = root / "data_global" / f"glob_Y{age:03d}.npy"
        source = np.load(path, mmap_mode="r", allow_pickle=False)
        if source.shape != (len(coords), 41, 12, 7) or source.dtype != np.float32:
            raise ValueError(f"Unexpected shape or type in {path.name}")
        for start in range(0, len(coords), 1024):
            end = min(start + 1024, len(coords))
            data[start:end, col] = source[start:end, years, 11, :2]
        del source
        print(f"Read December snapshots for initial age {age}", flush=True)
    if not np.isfinite(data).all() or (data < 0).any():
        raise ValueError("Unexpected nonfinite or negative historical target values")
    return coords, data


def sums_by_block(values, group, blocks):
    matrix = np.zeros((blocks, *values.shape[1:]), dtype=np.float64)
    np.add.at(matrix, group, values)
    return matrix


def improvement(numerator, baseline):
    return np.divide(baseline - numerator, baseline, out=np.zeros_like(numerator), where=baseline > 0)


def median_bins(x, y):
    edges = np.unique(np.quantile(x, np.linspace(.05, .95, 13)))
    bins = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        keep = (x >= lo) & (x < hi)
        if keep.sum() < 100:
            continue
        bins.append([float(np.median(x[keep])), *np.quantile(y[keep], [.1, .5, .9]).tolist(), int(keep.sum())])
    return bins


def age_mse(loss, draws):
    errors = loss.sum(axis=0)
    sampled = (draws @ loss.reshape(len(loss), -1)).reshape(-1, *loss.shape[1:])
    scores = improvement(errors[1:], errors[:1])
    ci = np.quantile(improvement(sampled[:, 1:], sampled[:, :1]), [.025, .975], axis=0)
    return scores.tolist(), ci.tolist()


def historical(root):
    coords, state = historical_states(root)
    bins, group = np.unique(coords // 20, axis=0, return_inverse=True)
    n = np.bincount(group)
    draws = np.random.default_rng(BOOTSTRAP_SEED).multinomial(len(bins), np.full(len(bins), 1/len(bins)),
                                                           size=BOOTSTRAP_DRAWS)
    previous = state[:, :, 1] - state[:, :, 0]
    current = state[:, :, 1]
    squared = sums_by_block(previous ** 2, group, len(bins))
    predictor_energy = squared.sum(axis=0) - squared
    if (predictor_energy <= 0).any():
        raise ValueError("A fitted slope would be unidentifiable")

    result = {"sites": len(coords), "blocks": len(bins), "block_degrees": 10, "forecast_origin_year": 20,
              "target_order": list(TARGETS), "baseline_and_model_order": list(MODELS),
              "read_years": [10, 20, 30, 40], "observations_per_horizon": len(coords)*len(AGES),
              "bootstrap_draws": BOOTSTRAP_DRAWS, "bootstrap_seed": BOOTSTRAP_SEED, "horizons": {}}
    for horizon, target_pos in [(10, 2), (20, 3)]:
        truth = state[:, :, target_pos]
        change = truth - current
        cross = sums_by_block(previous * change, group, len(bins))
        training_cross = cross.sum(axis=0) - cross
        slope = np.clip(training_cross/predictor_energy, 0, 2)
        common_slope = np.clip(training_cross.sum(axis=1)/predictor_energy.sum(axis=1), 0, 2)
        predictions = [current, np.maximum(current + (horizon/10)*previous, 0),
                       np.maximum(current + slope[group]*previous, 0)]
        error = np.stack([sums_by_block((y-truth) ** 2, group, len(bins)) for y in predictions], axis=1)
        common = np.maximum(current + common_slope[group,None,:]*previous, 0)
        common_error = sums_by_block((common-truth)**2, group, len(bins))
        compare_common = np.stack([common_error, error[:, 2]], axis=1)
        age_specific_gain, age_specific_ci = age_mse(compare_common.sum(axis=2), draws)
        age_effect, age_ci = age_mse(error, draws)
        summary_effect, summary_ci = age_mse(error.sum(axis=2), draws)
        pooled_mse = error.sum(axis=(0, 2)) / (len(coords)*len(AGES))
        result["horizons"][str(horizon)] = {
            "pooled_rmse": np.sqrt(pooled_mse).tolist(),
            "gain_relative_to_persistence": summary_effect, "gain_ci95": summary_ci,
            "age_relative_gain": age_effect, "age_gain_ci95": age_ci,
            "fitted_slope_q10_q50_q90": np.quantile(slope, [.1, .5, .9], axis=0).tolist(),
            "same_multiplier_for_all_ages": {
                "pooled_rmse": np.sqrt(common_error.sum(axis=(0, 1))/(len(coords)*len(AGES))).tolist(),
                "multiplier_q10_q50_q90": np.quantile(common_slope, [.1,.5,.9], axis=0).tolist(),
                "age_specific_mse_gain_relative_to_common": age_specific_gain[0],
                "age_specific_gain_ci95": [row[0] for row in age_specific_ci],
            },
        }
        if horizon == 20:
            result["conditional_change"] = [[median_bins((2*previous[:, band, target]).ravel(),
                                                          change[:, band, target].ravel())
                                             for band in AGE_BANDS] for target in range(2)]
            summed = error.sum(axis=2)
            result["spatial"] = [{"lon": int(-175+10*col), "lat": int(85-10*row), "sites": int(size),
                                  "relative_gain": improvement(v[1:], v[:1]).tolist(),
                                  "persistence_rmse": np.sqrt(v[0]/(size*len(AGES))).tolist()}
                                 for (row,col), size, v in zip(bins, n, summed)]
        print(f"Scored the {horizon}-year historical horizon across {len(bins)} held-out blocks", flush=True)
    return result


def read_submission(path):
    ids, values = [], []
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.reader(file)
        if next(reader) != ["id", "height", "agb"]:
            raise ValueError(f"Unexpected prediction fields in {path.name}")
        for ident, height, agb in reader:
            ids.append(ident)
            values.append((float(height), float(agb)))
    predictions = np.array(values, dtype=np.float64)
    if not np.isfinite(predictions).all() or (predictions < 0).any():
        raise ValueError(f"Nonfinite or negative prediction in {path.name}")
    return ids, predictions


def age_reference(initial_states):
    age_grid = np.log(np.asarray(AGES, dtype=np.float64))
    endpoint = np.log(np.asarray(AGES, dtype=np.float64) + 40)
    hi = np.clip(np.searchsorted(age_grid, endpoint), 1, len(AGES)-1)
    lo = hi - 1
    fraction = np.clip((endpoint - age_grid[lo])/(age_grid[hi] - age_grid[lo]), 0, 1)
    low_values, high_values = initial_states[:, :, lo, :2], initial_states[:, :, hi, :2]
    interpolated = (1-fraction)[None,None,:,None]*low_values + fraction[None,None,:,None]*high_values
    return np.maximum(interpolated / SCALES, 0).reshape(-1, 2)


def compare_scenarios(competition, p8_path, final_path):
    with (competition / "sites_ssp.csv").open(encoding="utf-8-sig", newline="") as file:
        sites = [row["site"] for row in csv.DictReader(file)]
    ids = [f"{sc}_{site}_{age}" for sc in SCENARIOS for site in sites for age in AGES]
    if len(sites) != 6171 or len(set(sites)) != len(sites):
        raise ValueError("Expected 6,171 common scenario sites")
    ref_ids, _ = read_submission(competition / "sample_submission.csv")
    base_ids, base = read_submission(p8_path)
    final_ids, final = read_submission(final_path)
    if not (ref_ids == base_ids == final_ids == ids):
        raise ValueError("Prediction order differs from (scenario, site, seed age)")
    initials = []
    for scenario in SCENARIOS:
        with np.load(competition / f"test_{scenario}.npz", allow_pickle=False) as source:
            initial = source["test_y0"]
        if initial.shape != (len(sites), len(AGES), 7) or not np.isfinite(initial).all():
            raise ValueError(f"Unexpected initial-state array in {scenario}")
        initials.append(initial)
    initials = np.stack(initials).astype(np.float64)
    anchor = age_reference(initials)
    blend = .85*base + .15*anchor
    error = float(np.max(np.abs(blend-final)))
    if error > 1e-9:
        raise ArithmeticError(f"Archived blend differs from 85:15 replay by {error:g}")
    cube = np.stack([base, anchor, final]).reshape(3, 2, len(sites), len(AGES), 2)
    gaps = cube[:, 1] - cube[:, 0]
    shift = cube[2] - cube[0]
    contrast_shift = gaps[2] - gaps[0]
    reference_contribution = .15*gaps[1]
    np.testing.assert_allclose(gaps[2] - .85*gaps[0], reference_contribution, atol=1e-9, rtol=0)
    flips = {}
    main_flip_details = []
    for threshold in (.005, .01, .02):
        eligible = (np.abs(gaps[0]) >= threshold) & (np.abs(gaps[2]) >= threshold)
        flipped = eligible & (np.sign(gaps[0]) != np.sign(gaps[2]))
        flips[str(threshold)] = {"eligible": eligible.sum(axis=(0, 1)).tolist(),
                                 "opposite_sign": flipped.sum(axis=(0, 1)).tolist()}
        if threshold == .01:
            main_flip_details = [eligible.sum(axis=0).tolist(), flipped.sum(axis=0).tolist()]

    density = []
    for target in range(2):
        x, y = gaps[0, ..., target], reference_contribution[..., target]
        rx, ry = np.max(np.abs(np.quantile([x, y], [.005, .995], axis=(1, 2))), axis=0)
        x_edges, y_edges = np.linspace(-rx, rx, 61), np.linspace(-ry, ry, 51)
        h, _, _ = np.histogram2d(x.ravel(), y.ravel(), bins=(x_edges, y_edges))
        density.append({"x_edges": x_edges.tolist(), "y_edges": y_edges.tolist(),
                        "counts": h.astype(int).tolist(), "inside": int(h.sum())})

    different = np.abs(initials[1]-initials[0]) > 1e-6
    print(f"Aligned all {len(ids):,} forecast rows and replayed the 85:15 blend", flush=True)
    return {
        "sites": len(sites), "prediction_rows": len(ids), "paired_sites_by_age": len(sites)*len(AGES),
        "scale_divisors": SCALES, "scenario_difference": "SSP5-8.5 minus SSP1-2.6",
        "rows_aligned_to_sample": True, "max_abs_blend_replay_error": error,
        "sha256": {"P8": fingerprint(p8_path), "final": fingerprint(final_path)},
        "age_reference_source": "Raw competition test_y0, log-age interpolation and endpoint clamping",
        "initial_state_difference_threshold": 1e-6,
        "initial_state_pairs_with_any_changed_channel": int(different.any(axis=2).sum()),
        "initial_state_pairs_changed_per_channel": different.sum(axis=(0,1)).tolist(),
        "forecast_modes": ["P8", "age_reference", "final"], "weight_P8": .85, "weight_age_reference": .15,
        "quantile_levels": [.1, .25, .5, .75, .9],
        "paired_gap_quantiles_by_age": np.quantile(gaps, [.1, .25, .5, .75, .9], axis=1).tolist(),
        "paired_gap_abs_median": np.median(np.abs(gaps), axis=(1,2)).tolist(),
        "paired_gap_abs_median_by_age": np.median(np.abs(gaps), axis=1).tolist(),
        "gap_strength_change_abs_median_by_age": np.median(np.abs(contrast_shift), axis=0).tolist(),
        "prediction_shift_abs_median": np.median(np.abs(shift), axis=(0,1,2)).tolist(),
        "prediction_shift_abs_p90": np.quantile(np.abs(shift), .9, axis=(0,1,2)).tolist(),
        "prediction_shift_median_by_age": np.median(shift, axis=(0,1)).tolist(),
        "opposite_sign": flips, "edge_sign_counts_by_age_at_0p01": main_flip_details,
        "p8_gap_vs_reference_contribution_density": density,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--historical", type=Path, help="Unpacked official historical dataset")
    parser.add_argument("--competition", type=Path, help="Competition public directory")
    parser.add_argument("--p8", type=Path)
    parser.add_argument("--final", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    forecasts = [args.competition, args.p8, args.final]
    if any(forecasts) and not all(forecasts):
        parser.error("The forecast comparison needs --competition, --p8 and --final")
    if not args.historical and not all(forecasts):
        parser.error("Supply --historical or the three forecast inputs")
    args.out.mkdir(parents=True, exist_ok=True)
    if all(forecasts):
        output_json(args.out / "future_predictions.json", compare_scenarios(*forecasts))
    if args.historical:
        output_json(args.out / "historical_trend.json", historical(args.historical))


if __name__ == "__main__":
    main()
