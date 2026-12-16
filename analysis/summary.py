"""Split-half reliability in PCS; input is the retained behavioural index."""

import json
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from scipy import stats

CONDITIONS = ("Target present", "Target absent")
SEED = 20261112


def source_ledger():
    return pd.read_csv(Path(__file__).with_name("scene_groups.csv"))


def save_json(path, value):
    def convert(v):
        if isinstance(v, np.generic):
            return v.item()
        if isinstance(v, Path):
            return str(v)
        raise TypeError(type(v).__name__)

    Path(path).write_text(
        json.dumps(value, indent=2, default=convert, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def partition_stats(matrix, a, b, columns=None):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        ma = np.nanmedian(matrix[a], axis=0)
        mb = np.nanmedian(matrix[b], axis=0)
    # Bootstrap multiplicities affect medians, but coverage requires distinct people.
    n_a = np.isfinite(matrix[np.unique(a)]).sum(axis=0)
    n_b = np.isfinite(matrix[np.unique(b)]).sum(axis=0)
    valid = (n_a >= 2) & (n_b >= 2) & np.isfinite(ma) & np.isfinite(mb)
    col = np.arange(matrix.shape[1]) if columns is None else columns
    col = col[valid[col]]
    if len(col) < 10:
        return np.nan, len(col), ma, mb, valid
    return float(stats.spearmanr(ma[col], mb[col]).statistic), len(col), ma, mb, valid


def reliability(b, out, splits=500, bootstraps=1000):
    ids = np.sort(b.participant.unique())
    midpoint = len(ids) // 2
    scenes = np.sort(b.scene.unique())
    matrices = {
        condition: b[b.correct.eq(1) & b.condition.eq(condition)]
        .pivot(index="participant", columns="scene", values="rt_seconds")
        .reindex(index=ids, columns=scenes)
        .to_numpy()
        for condition in CONDITIONS
    }
    rng = np.random.default_rng(SEED)
    records, references, first = [], {}, None
    for split in range(splits):
        order = rng.permutation(len(ids))
        a, c = order[:midpoint], order[midpoint:]
        if first is None:
            first = (a.copy(), c.copy())
        for condition, matrix in matrices.items():
            rho, n, ma, mb, valid = partition_stats(matrix, a, c)
            records.append(
                dict(split=split, condition=condition, rho=rho, paired_scenes=n)
            )
            if split == 0:
                references[condition] = pd.DataFrame(
                    dict(scene=scenes, half_a=ma, half_b=mb, included=valid)
                )
    repeated = pd.DataFrame(records)
    repeated.to_csv(out / "reliability_partitions.csv", index=False)
    halves = pd.DataFrame(
        dict(
            participant=ids,
            half=["a" if i in first[0] else "b" for i in range(len(ids))],
        )
    )
    halves.to_csv(out / "reliability_reference_halves.csv", index=False)
    result = {}
    bootstrap_rows, source_bootstrap_rows = [], []
    rng = np.random.default_rng(SEED + 1)
    for condition, matrix in matrices.items():
        references[condition].to_csv(
            out
            / (
                "reliability_reference_"
                + ("tp" if condition == CONDITIONS[0] else "ta")
                + ".csv"
            ),
            index=False,
        )
        rhos = []
        for i in range(bootstraps):
            a = rng.choice(first[0], size=len(first[0]), replace=True)
            c = rng.choice(first[1], size=len(first[1]), replace=True)
            columns = rng.integers(0, len(scenes), len(scenes))
            rho, n, *_ = partition_stats(matrix, a, c, columns)
            if np.isfinite(rho):
                rhos.append(rho)
                bootstrap_rows.append(
                    dict(condition=condition, replicate=i, rho=rho, paired_scenes=n)
                )
        sub = repeated[repeated.condition.eq(condition)]
        ref = sub.iloc[0]
        # Resampling observers inside small halves adds measurement noise to
        # their scene medians and can shift the bootstrap away from the observed
        # correlation. Retain that calculation as a diagnostic, not a CI.
        ref_frame = references[condition].query("included").copy()
        ref_frame = ref_frame.merge(
            source_ledger()[["scene", "source_group"]],
            on="scene",
            validate="one_to_one",
        )
        source_groups = ref_frame.source_group.unique()
        group_indices = [
            np.flatnonzero(ref_frame.source_group.to_numpy() == g)
            for g in source_groups
        ]
        source_rhos = []
        for replicate in range(bootstraps):
            idx = np.concatenate(
                [
                    group_indices[j]
                    for j in rng.integers(0, len(source_groups), len(source_groups))
                ]
            )
            rho = float(
                stats.spearmanr(
                    ref_frame.half_a.to_numpy()[idx], ref_frame.half_b.to_numpy()[idx]
                ).statistic
            )
            source_rhos.append(rho)
            source_bootstrap_rows.append(
                dict(
                    condition=condition,
                    replicate=replicate,
                    rho=rho,
                    paired_scenes=len(idx),
                )
            )
        result[condition] = dict(
            partitions=splits,
            participants_per_half=[midpoint, len(ids) - midpoint],
            rho_median=float(sub.rho.median()),
            rho_q25=float(sub.rho.quantile(0.25)),
            rho_q75=float(sub.rho.quantile(0.75)),
            paired_scenes_min=int(sub.paired_scenes.min()),
            paired_scenes_median=float(sub.paired_scenes.median()),
            reference_rho=float(ref.rho),
            reference_paired_scenes=int(ref.paired_scenes),
            reference_ci95=np.quantile(source_rhos, [0.025, 0.975]).tolist(),
            bootstrap_replicates=len(source_rhos),
            interval_scope="source-group bootstrap conditional on the fixed reference observer halves",
            participant_bootstrap_diagnostic_percentiles=np.quantile(
                rhos, [0.025, 0.975]
            ).tolist(),
        )
        print("Reliability", condition, result[condition], flush=True)
    pd.DataFrame(bootstrap_rows).to_csv(
        out / "reliability_participant_bootstrap_diagnostic.csv", index=False
    )
    pd.DataFrame(source_bootstrap_rows).to_csv(
        out / "reliability_reference_source_bootstrap.csv", index=False
    )
    save_json(out / "reliability_summary.json", result)
    return repeated, references, result
