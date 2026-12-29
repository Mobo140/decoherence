"""Render the frozen physics-Transformer ablation; never fit or select a model."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

ARMS = ("raw", "time", "physics", "residual")
LABELS = {
    "ru": ("Исходный", "С временем", "С физическими признаками", "С поправкой"),
    "en": ("Raw", "Time control", "Physics features", "Physics residual"),
}


def load(path: Path) -> dict:
    return json.loads(path.read_text())


def average(rows: list[dict], field: str, digits: int = 2) -> str:
    values = np.array([row[field] for row in rows])
    return rf"${values.mean():.{digits}f}\pm{values.std(ddof=1):.{digits}f}$"


def table(headers: list[str], rows: list[list[str]], caption: str, label: str) -> str:
    return "\n".join([
        r"\begin{table}[htbp]", r"\centering\small",
        r"\setlength{\tabcolsep}{5pt}", r"\renewcommand{\arraystretch}{1.4}",
        rf"\caption{{{caption}}}\label{{{label}}}",
        r"\begin{tabular}{|" + "|".join(["l"] + ["c"] * (len(headers) - 1)) + "|}",
        r"\hline", " & ".join(headers) + r" \\ \hline",
        *[" & ".join(row) + r" \\ \hline" for row in rows],
        r"\end{tabular}", r"\end{table}", "",
    ])


def plot(root: Path, data: dict, contrasts: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from src.visualization.publication import PALETTE, apply_publication_style

    apply_publication_style(9)
    fig, (left, right) = plt.subplots(1, 2, figsize=(7.1, 3.2))
    seeds = sorted({row["seed"] for row in data["test"]})
    for i, seed in enumerate(seeds):
        rows = {r["arm"]: r for r in data["test"] if r["seed"] == seed}
        left.plot(range(4), [rows[a]["mae"] for a in ARMS], "-" + ("o", "s", "D")[i],
                  color=PALETTE[i], markersize=4, label=f"Repeat {i + 1}")
        row = next(r for r in contrasts["contrasts"]
                   if r["seed"] == seed and r["a"] == "physics" and r["b"] == "time")
        right.hlines(i + 1, *row["ci95"], color=PALETTE[i], linewidth=2)
        right.plot(row["delta_mae"], i + 1, ("o", "s", "D")[i], color=PALETTE[i], markersize=4)
    left.set(xticks=range(4), xticklabels=["Raw", "Time", "Physics", "Residual"],
             ylabel="Test MAE (time units)", title="A  Identical measured windows")
    left.tick_params(axis="x", labelsize=8)
    left.legend(fontsize=8)
    left.grid(axis="y", alpha=.15)
    right.axvline(0, color=".5", linestyle="--", linewidth=1)
    right.set(yticks=[1, 2, 3], yticklabels=["1", "2", "3"], ylim=(.5, 3.5),
              xlabel="Physics minus time-control MAE", ylabel="Training repeat",
              title="B  Paired 95% trajectory intervals")
    right.grid(axis="x", alpha=.15)
    fig.tight_layout(w_pad=2.2)
    for extension in ("pdf", "png"):
        fig.savefig(root / f"physics_comparison.{extension}", dpi=300,
                    bbox_inches="tight", pad_inches=.1)
    plt.close(fig)



def audit(root: Path, data: dict) -> None:
    """Check actual split separation and record prior validity after selection."""
    from src import studies
    from src.data.kondo_physics_features import KondoPhysicsFeatures

    seed = int(next(iter(data["protocol"]["source"])))
    development = studies.development(root / "study", seed)
    heldout = studies.fresh_test(root / "study", seed)
    sources = (("train", development, development.train_idx),
               ("validation", development, development.val_idx),
               ("test", heldout, heldout.test_idx))
    groups = {name: np.unique(ds.trajectory_id[idx]) for name, ds, idx in sources}
    for i, a in enumerate(groups):
        for b in list(groups)[i + 1:]:
            if np.intersect1d(groups[a], groups[b]).size:
                raise ValueError(f"Trajectory overlap: {a}, {b}")
    overrides = dict(data["protocol"]["configs"]["physics"]["model_overrides"])
    feature = KondoPhysicsFeatures(overrides["n_shots"], overrides["time_horizon"])
    rows = []
    for name, ds, idx in sources:
        context = feature.transform(ds.sequences[idx], ds.feature_names, ds.t_obs[idx], ds.metadata["dt"])
        rows.append(dict(split=name, n_trajectories=len(groups[name]), n_windows=len(idx),
                         valid_decay_fraction=float(context[:, 8].mean()),
                         poor_fit_fraction=float((context[:, 4] < feature.minimum_r2).mean()),
                         nondecay_fraction=float((context[:, 3] >= -feature.minimum_decay_rate).mean()),
                         any_floor_fraction=float((context[:, 9] > 0).mean()),
                         mean_floor_fraction=float(context[:, 9].mean())))
    limits = []
    for seed in sorted({row["seed"] for row in data["test"]}):
        with np.load(root / "study" / str(seed) / "test_predictions.npz") as predictions:
            actual = predictions["actual"]
            for row in data["selection"]["validation"]:
                if row["seed"] != seed:
                    continue
                cap = row["prediction_cap"]
                values = predictions[row["arm"]]
                limits.append(dict(seed=seed, arm=row["arm"], cap=cap,
                    target_trajectories_above_cap=int(len(np.unique(predictions["trajectory_id"][actual > cap]))),
                    predictions_at_upper=int(np.isclose(values, np.maximum(predictions["t_obs"], cap), atol=1e-6, rtol=0).sum()),
                    predictions_at_observation=int(np.isclose(values, predictions["t_obs"], atol=1e-6, rtol=0).sum())))
    (root / "feature_audit.json").write_text(json.dumps(dict(
        disjoint_trajectory_groups=True, splits=rows, output_limits=limits), indent=2) + "\n")


def render(root: Path) -> None:
    data = load(root / "study/results.json")
    contrasts = load(root / "contrasts.json")
    validation = data["selection"]["validation"]
    parameters = {r["arm"]: r["n_parameters"] for r in contrasts["parameter_counts"]}
    for language in ("ru", "en"):
        rows = []
        for arm, name in zip(ARMS, LABELS[language]):
            test = [r for r in data["test"] if r["arm"] == arm]
            val = [r["mae"] for r in validation if r["arm"] == arm]
            rows.append([name, str(parameters[arm]), f"{np.mean(val):.2f}",
                         average(test, "mae"), average(test, "r2", 3)])
        if language == "ru":
            headers = ["Вариант", "Параметров", "MAE, проверка", "MAE, тест", "$R^2$, тест"]
            caption = ("Физические признаки при одинаковых данных. Проверочная MAE усреднена "
                       "по трём обучениям; тестовые показатели --- среднее и выборочное "
                       "стандартное отклонение. Все обучения используют один общий физический тест.")
            paired_headers = ["Сравнение", "Обучение", r"$\Delta\mathrm{MAE}$", "95\\%-интервал"]
            paired_caption = ("Парные разности MAE на общих тестовых траекториях. "
                              "Отрицательный знак означает меньшую ошибку первого варианта. "
                              "Интервалы рассчитаны при фиксированных сетях, без поправки "
                              "на множественные сравнения.")
        else:
            headers = ["Variant", "Parameters", "Val. MAE", "Test MAE", "Test $R^2$"]
            caption = ("Matched physics-feature ablation. Validation MAE is averaged over three "
                       "training repeats; test values are mean and sample standard deviation. "
                       "All repeats share one physical held-out ensemble.")
            paired_headers = ["Contrast", "Repeat", r"$\Delta\mathrm{MAE}$", "95\\% interval"]
            paired_caption = ("Paired MAE differences on common test trajectories. Negative values "
                              "favour the first variant. Intervals are conditional on fitted networks "
                              "and are not adjusted for multiple comparisons.")
        result = table(headers, rows, caption, f"tab:kondo_physics_{language}")
        summary_table = result
        paired = []
        for a, b in (("time", "raw"), ("physics", "time"), ("residual", "physics")):
            for i, row in enumerate(sorted(
                    [r for r in contrasts["contrasts"] if r["a"] == a and r["b"] == b],
                    key=lambda r: r["seed"])):
                lo, hi = row["ci95"]
                names = ({("time", "raw"): "Время $-$ исходный",
                          ("physics", "time"): "Признаки $-$ время",
                          ("residual", "physics"): "Поправка $-$ признаки"} if language == "ru"
                         else {("time", "raw"): "Time control $-$ raw",
                               ("physics", "time"): "Physics $-$ time control",
                               ("residual", "physics"): "Residual $-$ physics"})
                paired.append([names[(a, b)], str(i + 1), f"{row['delta_mae']:.2f}",
                               rf"$[{lo:.2f},\,{hi:.2f}]$"])
        result += table(paired_headers, paired, paired_caption, f"tab:kondo_physics_paired_{language}")
        diagnostics = []
        for arm, name in zip(ARMS, LABELS[language]):
            test = [dict(r, upper_mae=r["by_time"][3]["mae"], over_percent=100*r["over_rate"])
                    for r in data["test"] if r["arm"] == arm]
            diagnostics.append([name, average(test, "trajectory_equal_mae"),
                                average(test, "upper_mae"), average(test, "weighted_cost"),
                                average(test, "over_percent", 1)])
        extra_headers = (["Вариант", "MAE, траект.", "MAE, верх.", "$C_3$", r"Завыш., \%"]
                         if language == "ru" else
                         ["Variant", "Trajectory MAE", "Upper-quartile MAE", "$C_3$", r"Over, \%"])
        extra_caption = ("Дополнительные показатели на том же общем тесте: среднее и стандартное "
                         "отклонение трёх обучений. Траекторная MAE даёт равный вес траекториям; "
                         "верхний квартиль задан по обучающим меткам. Стоимость имеет штраф 3:1."
                         if language == "ru" else
                         "Additional metrics on the same shared test: mean and sample standard "
                         "deviation across three fits. Trajectory MAE gives equal trajectory weights; "
                         "the upper quartile is defined by training labels. Cost uses a 3:1 penalty.")
        result += table(extra_headers, diagnostics, extra_caption, f"tab:kondo_physics_details_{language}")
        if language == "en":
            main_summary = summary_table.replace(r"\begin{table}[htbp]", r"\begin{table*}[t]").replace(r"\end{table}", r"\end{table*}")
            Path("paper/paper_2/kondo_physics_summary.tex").write_text(main_summary)
            result = result[len(summary_table):]
            result = result.replace(r"\begin{table}[htbp]", r"\begin{table*}[t]")
            result = result.replace(r"\end{table}", r"\end{table*}")
        destination = (Path("paper/kondo_physics_results_ru.tex") if language == "ru"
                       else Path("paper/paper_2/kondo_physics_results.tex"))
        destination.write_text(result)
    plot(root, data, contrasts)
    audit(root, data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--root", type=Path,
                        default=Path("experiments/results/kondo_physics_comparison_20261213"))
    render(parser.parse_args().root)
