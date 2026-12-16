"""Generate Figures 1 and 3 from the released derivative event tables."""

from __future__ import annotations

import hashlib
import importlib
import json
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd
from PIL import Image
from scipy.ndimage import gaussian_filter

CONDITIONS = ("Target present", "Target absent")
COLORS = ("#0072B2", "#D55E00")
SCENE = "0039.jpg"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_json(path, value):
    path.write_text(
        json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


def figure_task(
    repo,
    fix,
    out,
    palette="RdYlGn",
    subset="all_valid",
    *,
    fade_low_density=False,
    output_stem=None,
    scene=SCENE,
    scene_image=None,
    cue_images=None,
):
    asset = repo / "examples"
    use_custom_stimuli = (
        scene_image is not None or cue_images is not None or scene != SCENE
    )
    if use_custom_stimuli and (
        scene_image is None or cue_images is None or len(cue_images) != 2
    ):
        raise ValueError(
            "A custom scene requires the scene image and ordered TP/TA cue images"
        )
    scene_image = scene_image if use_custom_stimuli else asset / "0039.jpg"
    cue_images = (
        cue_images
        if use_custom_stimuli
        else (asset / "illustrative_tape.jpg", asset / "illustrative_hammer.jpg")
    )
    with Image.open(scene_image) as source:
        if source.width * 3 != source.height * 4:
            raise ValueError(
                "Scene aspect ratio must match the 1024 × 768 acquisition display"
            )
        display = source.convert("RGB")
        if display.size != (1024, 768):
            display = display.resize((1024, 768), Image.Resampling.LANCZOS)
        image = np.asarray(display)
    assert image.shape[:2] == (768, 1024)
    cues = []
    for cue in cue_images:
        with Image.open(cue) as source:
            display = source.convert("RGB")
            display.thumbnail((960, 960), Image.Resampling.LANCZOS)
            cues.append(np.asarray(display))
    target = pd.read_csv(asset / "target_present_roi.csv").set_index("scene").loc[scene]
    variants = {}
    grids = {}
    for name, correct_only in [("all_valid", False), ("correct_only", True)]:
        variants[name] = {}
        for condition in CONDITIONS:
            data = fix[fix.scene.eq(scene) & fix.condition.eq(condition)].copy()
            if correct_only:
                data = data[data.correct.eq(1)]
            valid = (
                np.isfinite(data.x)
                & np.isfinite(data.y)
                & data.x.between(0, 1024, inclusive="left")
                & data.y.between(0, 768, inclusive="left")
            )
            inside = data[valid].copy()
            assert len(inside) > 0
            # Each participant contributes equal probability mass; not duration.
            counts = inside.groupby("participant").x.transform("size")
            n = inside.participant.nunique()
            hist, _, _ = np.histogram2d(
                inside.y,
                inside.x,
                bins=(192, 256),
                range=((0, 768), (0, 1024)),
                weights=1 / (n * counts),
            )
            density = gaussian_filter(hist, sigma=8, mode="reflect") / 16.0
            assert np.isclose(density.sum() * 16, 1)
            grids[name, condition] = density
            variants[name][condition] = {
                "participants": int(n),
                "trials": int(
                    data[["participant", "scene"]].drop_duplicates().shape[0]
                ),
                "fixations": len(inside),
                "outside_or_nonfinite": int((~valid).sum()),
            }
    scaled_grids = [
        value for (name, _), value in grids.items() if subset in (name, "both")
    ]
    vmax = max(float(value.max()) for value in scaled_grids) * 1e6
    plt.rcParams.update(
        {"font.family": "DejaVu Sans", "font.size": 9, "pdf.fonttype": 42}
    )
    for name in variants:
        if subset != "both" and name != subset:
            continue
        fig = plt.figure(figsize=(7.2, 4.9), layout="constrained")
        gs = fig.add_gridspec(3, 2, height_ratios=[1.5, 0.13, 1.0])
        for j, condition in enumerate(CONDITIONS):
            ax = fig.add_subplot(gs[0, j])
            ax.imshow(image)
            ax.axis("off")
            d = grids[name, condition] * 1e6
            relative = np.clip(d / vmax, 0, 1)
            alpha = 0.92 * np.power(relative, 0.2)
            if fade_low_density:
                # A display mask only. Keep the original density and shared scale.
                alpha *= np.clip((relative - 0.05) / 0.10, 0, 1)
            heat = ax.imshow(
                d,
                extent=(0, 1024, 768, 0),
                cmap=palette,
                vmin=0,
                vmax=vmax,
                alpha=alpha,
                interpolation="bilinear",
            )
            ia = ax.inset_axes([0.02, 0.65, 0.22, 0.32])
            ia.imshow(cues[j])
            ia.axis("off")
            if j == 0:
                ax.add_patch(
                    Rectangle(
                        (target["target_left"], target["target_top"]),
                        target["target_width"],
                        target["target_height"],
                        fill=False,
                        edgecolor="red",
                        linewidth=1.3,
                    )
                )
                ax.text(
                    -0.04,
                    1.1,
                    "a",
                    transform=ax.transAxes,
                    fontweight="bold",
                    fontsize=12,
                )
            n = variants[name][condition]
            ax.set_title(condition, color=COLORS[j], fontsize=10)
            ax.text(
                0.5,
                -0.045,
                f"{n['participants']} observers; {n['fixations']} fixations",
                transform=ax.transAxes,
                ha="center",
                va="top",
                fontsize=8,
            )
        cax = fig.add_subplot(gs[1, :])
        cax.axis("off")
        bar = cax.inset_axes([0.20, 0.53, 0.60, 0.42])
        fig.colorbar(
            plt.cm.ScalarMappable(norm=plt.Normalize(0, vmax), cmap=palette),
            cax=bar,
            orientation="horizontal",
        )
        bar.tick_params(labelsize=7, pad=1)
        bar.set_xlabel(
            "Mean observer fixation density (×10⁻⁶ pixel⁻²)", fontsize=8, labelpad=1
        )
        ax = fig.add_subplot(gs[2, :])
        ax.set(xlim=(0, 1), ylim=(0, 1))
        ax.axis("off")
        ax.text(0, 0.98, "b", fontweight="bold", fontsize=12)
        labels = [
            ("Blank", "0.5 s"),
            ("Target cue", "1 s"),
            ("Central fixation", "At least 1 s; gaze criterion"),
            ("Search and response", "Left: absent; right: present\nMaximum 12 s"),
        ]
        for j, (label, timing) in enumerate(labels):
            x = 0.035 + j * 0.25
            ax.add_patch(
                Rectangle(
                    (x, 0.34),
                    0.19,
                    0.40,
                    facecolor="#eee",
                    edgecolor="#777",
                    linewidth=0.8,
                )
            )
            ax.text(x + 0.095, 0.83, label, ha="center", fontsize=8)
            ax.text(x + 0.095, 0.22, timing, ha="center", va="top", fontsize=7)
            if j in [1, 3]:
                ia = ax.inset_axes([x + 0.005, 0.35, 0.18, 0.38])
                ia.imshow(cues[0] if j == 1 else image)
                ia.axis("off")
            if j == 2:
                ax.text(x + 0.095, 0.54, "+", ha="center", va="center", fontsize=23)
            if j < 3:
                ax.annotate(
                    "",
                    (x + 0.247, 0.54),
                    (x + 0.195, 0.54),
                    arrowprops={"arrowstyle": "->", "color": ".4"},
                )
        stem = output_stem or (
            "Figure_1_heatmaps_" + name + ("_red_green" if palette == "RdYlGn" else "")
        )
        fig.savefig(out / (stem + ".pdf"), bbox_inches="tight")
        fig.savefig(out / (stem + ".png"), dpi=250, bbox_inches="tight")
        plt.close(fig)
    selected = {k: v for k, v in variants.items() if subset == "both" or k == subset}
    return {
        "scene": scene,
        "variants": selected,
        "smoothing_sigma_pixels": 32,
        "grid_pixels": 4,
        "selected_subset": subset,
        "colour_scale_reference": "Maximum across the displayed maps.",
        "colour_map": palette,
        "opacity": (
            "0.92 * (density / shared maximum)**0.2, with a linear fade from zero at 5% to the standard opacity at 15% of the shared maximum."
            if fade_low_density
            else "0.92 * (density / shared maximum)**0.2; same in all maps."
        ),
        "normalisation": "Equal observer weight, each within-image fixation map has mass one; unweighted by fixation duration.",
        "shared_colour_max_density_per_pixel": vmax / 1e6,
        "target_box": "Present-cue object, TP panel only.",
        "duration": "Complete saved search-phase fixations to response, not target-truncated model scanpaths.",
    }


def global_figure(
    fix,
    sacc,
    out,
    pyxroot,
    *,
    histogram_style="original",
    output_stem="Figure_global_eye_movements",
):
    if pyxroot is not None:
        sys.path.insert(0, str(pyxroot))
    import polars as pl
    from pyxations.visualization.visualization import Visualization

    vis = Visualization(out, "eyelink")
    f = fix.loc[
        np.isfinite(fix.duration_ms) & fix.duration_ms.gt(0), ["duration_ms"]
    ].rename(columns={"duration_ms": "duration"})
    s = sacc[["ampDeg", "vPeak", "deg"]].copy()
    # The plotting API checks for a direction-category column but its polar
    # plot uses the preserved continuous angle; no category is inferred here.
    s["dir"] = ""
    valid_amp = np.isfinite(s.ampDeg) & s.ampDeg.gt(0)
    valid_angle = np.isfinite(s.deg)
    valid_peak = valid_amp & np.isfinite(s.vPeak) & s.vPeak.gt(0)
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.1), layout="constrained")
    vis.fix_duration(pl.from_pandas(f), axs=axes[0, 0])
    # Display zoom only: retain the full sample and original density normalisation.
    axes[0, 0].set_xlim(0, 1500)
    if histogram_style == "wide_amplitude_bins":
        # Keep the Pyxations range, sample and density normalisation.
        axes[0, 1].hist(
            s.loc[valid_amp, "ampDeg"],
            bins=50,
            range=(0, 20),
            edgecolor="black",
            linewidth=0.6,
            density=True,
        )
        axes[0, 1].set_ylabel("Density")
    else:
        vis.sacc_amplitude(pl.from_pandas(s[valid_amp]), axs=axes[0, 1])
    if histogram_style in {"no_outlines", "black_fill"}:
        for ax in (axes[0, 0], axes[0, 1]):
            for bar in ax.patches:
                bar.set_edgecolor("none")
                if histogram_style == "black_fill":
                    bar.set_facecolor("black")
    vis.sacc_direction(pl.from_pandas(s[valid_angle]), axs=axes[1, 0], figs=fig)
    vis.sacc_main_sequence(pl.from_pandas(s[valid_peak]), axs=axes[1, 1])
    axes[1, 1].set_ylabel("Peak velocity (°/s)")
    axes[0, 1].set_title("Saccade amplitude")
    axes[0, 1].set_xlabel("Amplitude (°)")
    axes[1, 1].set_xlabel("Amplitude (°)")
    colorbar = fig.colorbar(
        axes[1, 1].collections[0], ax=axes[1, 1], pad=0.025, shrink=0.82
    )
    colorbar.set_label("Saccades per bin", fontsize=8)
    colorbar.ax.tick_params(labelsize=7)
    visible = [a for a in fig.axes if a is not axes[1, 0] and a is not colorbar.ax]
    for ax, letter in zip(visible, "abdc"):
        ax.title.set_fontsize(10)
        ax.tick_params(labelsize=8)
        ax.xaxis.label.set_fontsize(9)
        ax.yaxis.label.set_fontsize(9)
        ax.text(
            -0.13, 1.08, letter, transform=ax.transAxes, fontweight="bold", fontsize=12
        )
    for ax in visible:
        if ax.name == "polar":
            ax.set_title("Saccade direction", fontsize=10, pad=17)
            ax.set_theta_direction(-1)  # Saved angles use downward-positive screen Y.
    fig.savefig(out / (output_stem + ".pdf"), bbox_inches="tight")
    fig.savefig(out / (output_stem + ".png"), dpi=250, bbox_inches="tight")
    plt.close(fig)
    module = importlib.import_module("pyxations.visualization.visualization")
    return {
        "fixation_events": len(f),
        "saccade_events": len(s),
        "amplitude_positive_finite": int(valid_amp.sum()),
        "fixation_display_range_ms": [0, 1500],
        "histogram_style": histogram_style,
        "saccade_amplitude_bin_width_deg": 0.4
        if histogram_style == "wide_amplitude_bins"
        else 0.2,
        "fixations_above_1500_ms": int((f.duration > 1500).sum()),
        "trials_with_fixations": len(fix[["participant", "scene"]].drop_duplicates()),
        "trials_with_saccades": len(sacc[["participant", "scene"]].drop_duplicates()),
        "angle_finite": int(valid_angle.sum()),
        "main_sequence_positive_finite": int(valid_peak.sum()),
        "amplitude_above_20_deg": int((s.ampDeg > 20).sum()),
        "main_sequence_in_display_range": int(
            (valid_peak & s.ampDeg.between(0.1, 25) & s.vPeak.between(10, 1000)).sum()
        ),
        "weighting": "Pooled detector events from retained behavioural trials, both conditions and response outcomes.",
        "pyxations_plot_source_sha256": digest(Path(module.__file__)),
        "note": "Degrees and degrees per second are tracker event fields; no conversion from fixation displacements.",
    }


SEED = 20261112
COLOURS = dict(zip(CONDITIONS, COLORS))
from scipy.stats import spearmanr, wilcoxon


def clean(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(width=0.7, labelsize=8)


def panel(ax, letter, title):
    ax.set_title(title, loc="left", pad=12, fontsize=9)
    ax.text(-0.10, 1.08, letter, transform=ax.transAxes, fontweight="bold", fontsize=12)
    clean(ax)


def behavioural_figure(b, out, *, core_only=False, accuracy_dots=True):

    plt.rcParams.update(
        {"font.family": "DejaVu Sans", "font.size": 9, "pdf.fonttype": 42}
    )
    b = b.copy()
    correct = b[b.correct.eq(1)]
    accuracy = (
        b.groupby(["participant", "condition"]).correct.mean().unstack("condition")
    )
    participant_rt = (
        correct.groupby(["participant", "condition"])
        .rt_seconds.median()
        .unstack("condition")
        .dropna()
    )
    scene_rt = (
        correct.groupby(["scene", "condition"])
        .rt_seconds.median()
        .unstack("condition")
        .dropna()
    )
    assert len(accuracy) == b.participant.nunique() and accuracy.notna().all().all()
    assert len(scene_rt) == b.scene.nunique()

    def paired_test(values):
        # Avoid assigning different ranks to floating-point representations of ties.
        delta = (values[CONDITIONS[0]] - values[CONDITIONS[1]]).round(12)
        test = wilcoxon(
            delta, alternative="two-sided", zero_method="wilcox", correction=False
        )
        return dict(
            n=len(delta),
            nonzero=int(delta.ne(0).sum()),
            W=float(test.statistic),
            p=float(test.pvalue),
            medians=values.median().to_dict(),
        )

    def correlation(values):
        test = spearmanr(
            values[CONDITIONS[0]], values[CONDITIONS[1]], alternative="two-sided"
        )
        return dict(n=len(values), rho=float(test.statistic), p=float(test.pvalue))

    def p_label(p):
        return "p < 0.001" if p < 0.001 else f"p = {p:.3f}"

    rt_test, acc_test = paired_test(participant_rt), paired_test(accuracy)
    scene_corr, person_corr = correlation(scene_rt), correlation(participant_rt)

    def violin(ax, values, point_overlay=False):
        v = ax.violinplot(values, positions=[0, 1], showextrema=False, showmedians=True)
        for body, condition in zip(v["bodies"], CONDITIONS):
            body.set_facecolor(COLOURS[condition])
            body.set_alpha(0.58 if point_overlay else 0.7)
        v["cmedians"].set(color="#222222", linewidth=1.5, zorder=4)
        if point_overlay and accuracy_dots:
            rng = np.random.default_rng(SEED)
            for j, (condition, y) in enumerate(zip(CONDITIONS, values)):
                ax.scatter(
                    j + rng.uniform(-0.15, 0.15, len(y)),
                    y,
                    s=10,
                    color=COLOURS[condition],
                    alpha=0.7,
                    edgecolors="none",
                    zorder=3,
                )
        ax.set_xticks([0, 1], ["Present", "Absent"])
        ax.set_xlim(-0.45, 1.45)

    fig, axes = plt.subplots(
        1 if core_only else 2,
        2,
        figsize=(7.2, 2.8 if core_only else 6.4),
        layout="constrained",
        squeeze=False,
    )
    ax = axes[0, 0]
    panel(ax, "a", "Median correct-trial RT by participant")
    violin(ax, [participant_rt[c] for c in CONDITIONS])
    ax.set(ylabel="Median response time (s)", ylim=(0, 11.4))
    ax = axes[0, 1]
    panel(ax, "b", "Accuracy across participants")
    violin(ax, [100 * accuracy[c].to_numpy() for c in CONDITIONS], point_overlay=True)
    ax.set(
        ylabel="Correct responses (%)",
        ylim=(max(0, 10 * np.floor(accuracy.min().min() * 10) - 1), 103),
    )
    for ax, test in zip(axes[0], (rt_test, acc_test)):
        ax.text(
            0.5,
            0.035,
            f"Wilcoxon W = {test['W']:g}, {p_label(test['p'])}",
            transform=ax.transAxes,
            ha="center",
            va="bottom",
            fontsize=8,
        )
    for ax, letter, title, paired, corr in (
        ()
        if core_only
        else (
            (axes[1, 0], "c", "Response times by scene", scene_rt, scene_corr),
            (
                axes[1, 1],
                "d",
                "Response times by participant",
                participant_rt,
                person_corr,
            ),
        )
    ):
        panel(ax, letter, title)
        ax.scatter(
            paired[CONDITIONS[0]],
            paired[CONDITIONS[1]],
            s=12 if letter == "c" else 17,
            color="#555555",
            alpha=0.65,
            edgecolors="none",
        )
        ax.plot([0, 11], [0, 11], color=".7", ls="--", lw=0.8)
        ax.set(
            xlim=(0, 11),
            ylim=(0, 11),
            xlabel="Present median RT (s)",
            ylabel="Absent median RT (s)",
        )
        ax.set_aspect("equal", adjustable="box")
        annotation = (
            f"n = {corr['n']}\nSpearman ρ = {corr['rho']:.3f}, {p_label(corr['p'])}"
        )
        ax.text(
            0.97,
            0.045,
            annotation,
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            fontsize=8,
        )
    fig.savefig(out / "Figure_4_behaviour.pdf", bbox_inches="tight")
    fig.savefig(out / "Figure_4_behaviour.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    return {
        "accuracy_n_per_condition": accuracy.count().to_dict(),
        "minimum_accuracy": accuracy.min().to_dict(),
        "paired_rt_n": len(participant_rt),
        "paired_scenes": len(scene_rt),
        "scene_spearman_rho": scene_corr["rho"],
        "participant_median_rt_wilcoxon": rt_test,
        "participant_accuracy_wilcoxon": acc_test,
        "scene_rt_spearman": scene_corr,
        "participant_rt_spearman": person_corr,
    }


def reliability_figure(out, repeated, references, summary):
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.65), layout="constrained")
    for ax, cond, letter in zip(axes[:2], CONDITIONS, "ab"):
        data = references[cond].loc[lambda x: x.included]
        panel(
            ax, letter, cond.replace("Target ", "").capitalize() + ": observer halves"
        )
        ax.scatter(
            data.half_a,
            data.half_b,
            s=9,
            alpha=0.6,
            color=COLOURS[cond],
            edgecolors="none",
        )
        ax.plot([0, 11], [0, 11], color=".7", ls="--", lw=0.8)
        ax.set(
            xlim=(0, 11),
            ylim=(0, 11),
            xlabel="Half A median RT (s)",
            ylabel="Half B median RT (s)",
        )
        ax.text(
            0.05,
            0.92,
            f"ρ = {summary[cond]['reference_rho']:.2f}",
            transform=ax.transAxes,
            fontsize=8,
        )
    ax = axes[2]
    panel(ax, "c", "Variation across 500 partitions")
    for cond in CONDITIONS:
        ax.hist(
            repeated[repeated.condition.eq(cond)].rho,
            bins=22,
            density=True,
            histtype="step",
            linewidth=1.6,
            color=COLOURS[cond],
            label=cond.split()[1].capitalize(),
        )
    ax.set(xlabel="Split-half Spearman correlation", ylabel="Density")
    ax.legend(frameon=False, fontsize=7)
    for suffix in ("pdf", "png"):
        fig.savefig(
            out / f"Figure_5_reliability.{suffix}", dpi=300, bbox_inches="tight"
        )
    plt.close(fig)
