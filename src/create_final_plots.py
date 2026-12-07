import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


RESULTS_ROOT = Path("results/benchmark")
OUTPUT_DIR = RESULTS_ROOT / "plots"

MODEL_ORDER = [
    "YOLOv8m",
    "YOLO11m",
    "RT-DETR-L",
]

CLASS_ORDER = [
    "car",
    "pedestrian",
    "truck",
    "bus",
    "bicycle",
    "motorcycle",
]

SIZE_ORDER = [
    "small",
    "medium",
    "large",
]

TIME_ORDER = [
    "dawn/dusk",
    "daytime",
    "night",
]


def read_csv(path):
    if not path.exists():
        raise FileNotFoundError(
            f"Required input file not found: {path}"
        )

    with path.open(
        "r",
        encoding="utf-8",
        newline="",
    ) as file:
        return list(csv.DictReader(file))


def save_figure(fig, filename_stem):
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    png_path = (
        OUTPUT_DIR
        / f"{filename_stem}.png"
    )

    pdf_path = (
        OUTPUT_DIR
        / f"{filename_stem}.pdf"
    )

    fig.savefig(
        png_path,
        dpi=300,
        bbox_inches="tight",
    )

    fig.savefig(
        pdf_path,
        bbox_inches="tight",
    )

    plt.close(fig)

    print(f"Wrote: {png_path}")
    print(f"Wrote: {pdf_path}")


def annotate_bars(
    ax,
    bars,
    digits=3,
    vertical_offset=4,
):
    for bar in bars:
        height = bar.get_height()

        ax.annotate(
            f"{height:.{digits}f}",
            xy=(
                bar.get_x()
                + bar.get_width() / 2,
                height,
            ),
            xytext=(
                0,
                vertical_offset,
            ),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8,
        )


def grouped_bar_chart(
    categories,
    series,
    title,
    ylabel,
    filename_stem,
    ylim=(0.0, 1.0),
    figure_width=None,
):
    if figure_width is None:
        figure_width = max(
            8.0,
            len(categories) * 1.35,
        )

    fig, ax = plt.subplots(
        figsize=(
            figure_width,
            5.5,
        )
    )

    x = np.arange(
        len(categories)
    )

    series_count = len(series)

    total_width = 0.78

    bar_width = (
        total_width
        / series_count
    )

    for index, (
        series_name,
        values,
    ) in enumerate(series.items()):
        offset = (
            index
            - (series_count - 1) / 2
        ) * bar_width

        bars = ax.bar(
            x + offset,
            values,
            width=bar_width,
            label=series_name,
        )

        annotate_bars(
            ax,
            bars,
            digits=3,
        )

    ax.set_title(
        title,
        fontsize=14,
        pad=14,
    )

    ax.set_ylabel(
        ylabel
    )

    ax.set_xticks(
        x
    )

    ax.set_xticklabels(
        categories
    )

    ax.set_ylim(
        *ylim
    )

    ax.grid(
        axis="y",
        linestyle="--",
        alpha=0.35,
    )

    ax.legend(
        frameon=False,
        ncol=min(
            series_count,
            3,
        ),
    )

    fig.tight_layout()

    save_figure(
        fig,
        filename_stem,
    )


def create_overall_detector_plot():
    rows = read_csv(
        RESULTS_ROOT
        / "raw_detector_best_thresholds.csv"
    )

    lookup = {
        row["model"]: row
        for row in rows
    }

    categories = MODEL_ORDER

    series = {
        "Precision": [
            float(
                lookup[model]["precision"]
            )
            for model in categories
        ],
        "Recall": [
            float(
                lookup[model]["recall"]
            )
            for model in categories
        ],
        "F1": [
            float(
                lookup[model]["f1"]
            )
            for model in categories
        ],
    }

    grouped_bar_chart(
        categories=categories,
        series=series,
        title=(
            "Tuned Detector Performance "
            "Across 12 BDD100K Sequences"
        ),
        ylabel="Score",
        filename_stem=(
            "01_overall_detector_metrics"
        ),
        figure_width=9.5,
    )


def create_threshold_sweep_plot():
    rows = read_csv(
        RESULTS_ROOT
        / (
            "raw_detector_"
            "threshold_sweep_overall.csv"
        )
    )

    fig, ax = plt.subplots(
        figsize=(
            9.5,
            5.5,
        )
    )

    annotation_offsets = {
        "YOLOv8m": (
            12,
            20,
        ),
        "YOLO11m": (
            12,
            -26,
        ),
        "RT-DETR-L": (
            12,
            14,
        ),
    }

    for model in MODEL_ORDER:
        model_rows = [
            row
            for row in rows
            if row["model"] == model
        ]

        model_rows.sort(
            key=lambda row: float(
                row["threshold"]
            )
        )

        thresholds = [
            float(
                row["threshold"]
            )
            for row in model_rows
        ]

        f1_values = [
            float(
                row["f1"]
            )
            for row in model_rows
        ]

        ax.plot(
            thresholds,
            f1_values,
            marker="o",
            linewidth=2,
            label=model,
        )

        best_row = max(
            model_rows,
            key=lambda row: float(
                row["f1"]
            ),
        )

        best_threshold = float(
            best_row["threshold"]
        )

        best_f1 = float(
            best_row["f1"]
        )

        ax.annotate(
            (
                f"{model}: "
                f"threshold={best_threshold:.2f}, "
                f"F1={best_f1:.3f}"
            ),
            xy=(
                best_threshold,
                best_f1,
            ),
            xytext=(
                annotation_offsets[
                    model
                ]
            ),
            textcoords="offset points",
            fontsize=8,
            arrowprops={
                "arrowstyle": "-",
                "linewidth": 0.7,
            },
        )

    ax.set_title(
        "Confidence-Threshold Sweep",
        fontsize=14,
        pad=14,
    )

    ax.set_xlabel(
        "Detection confidence threshold"
    )

    ax.set_ylabel(
        "Aggregate F1"
    )

    ax.set_ylim(
        0.0,
        1.0,
    )

    ax.grid(
        linestyle="--",
        alpha=0.35,
    )

    ax.legend(
        frameon=False,
    )

    fig.tight_layout()

    save_figure(
        fig,
        "02_confidence_threshold_sweep",
    )


def create_timeofday_plot():
    rows = read_csv(
        RESULTS_ROOT
        / "detector_scenario_analysis.csv"
    )

    rows = [
        row
        for row in rows
        if (
            row["dimension"]
            == "timeofday"
        )
    ]

    lookup = {
        (
            row["category"],
            row["model"],
        ): float(
            row["f1"]
        )
        for row in rows
    }

    series = {
        model: [
            lookup[
                (
                    category,
                    model,
                )
            ]
            for category in TIME_ORDER
        ]
        for model in MODEL_ORDER
    }

    grouped_bar_chart(
        categories=[
            "Dawn/Dusk",
            "Daytime",
            "Night",
        ],
        series=series,
        title=(
            "Detector F1 by Time of Day"
        ),
        ylabel="F1 score",
        filename_stem=(
            "03_timeofday_f1"
        ),
        figure_width=9.5,
    )


def create_class_plot():
    rows = read_csv(
        RESULTS_ROOT
        / (
            "detector_class_"
            "analysis_overall.csv"
        )
    )

    lookup = {
        (
            row["class_name"],
            row["model"],
        ): float(
            row["f1"]
        )
        for row in rows
    }

    category_labels = [
        "Car",
        "Pedestrian",
        "Truck",
        "Bus",
        "Bicycle",
        "Motorcycle",
    ]

    fig, ax = plt.subplots(
        figsize=(
            12.0,
            5.8,
        )
    )

    x = np.arange(
        len(CLASS_ORDER)
    )

    bar_width = 0.23

    for model_index, model in enumerate(
        MODEL_ORDER
    ):
        values = [
            lookup[
                (
                    class_name,
                    model,
                )
            ]
            for class_name in CLASS_ORDER
        ]

        offset = (
            model_index - 1
        ) * bar_width

        bars = ax.bar(
            x + offset,
            values,
            width=bar_width,
            label=model,
        )

        annotate_bars(
            ax,
            bars,
            digits=3,
            vertical_offset=5,
        )

    ax.set_title(
        "Class-Level Detector F1",
        fontsize=14,
        pad=14,
    )

    ax.set_ylabel(
        "F1 score"
    )

    ax.set_xticks(
        x
    )

    ax.set_xticklabels(
        category_labels
    )

    ax.set_ylim(
        0.0,
        1.0,
    )

    ax.grid(
        axis="y",
        linestyle="--",
        alpha=0.35,
    )

    ax.legend(
        frameon=False,
        ncol=3,
    )

    ax.text(
        0.01,
        -0.15,
        (
            "Note: bicycle and motorcycle "
            "results use limited sample sizes."
        ),
        transform=ax.transAxes,
        fontsize=8,
        ha="left",
        va="top",
    )

    fig.tight_layout()

    save_figure(
        fig,
        "04_class_level_f1",
    )


def create_size_plot():
    rows = read_csv(
        RESULTS_ROOT
        / (
            "detector_size_"
            "analysis_overall.csv"
        )
    )

    lookup = {
        (
            row["size_category"],
            row["model"],
        ): float(
            row["recall"]
        )
        for row in rows
    }

    series = {
        model: [
            lookup[
                (
                    size,
                    model,
                )
            ]
            for size in SIZE_ORDER
        ]
        for model in MODEL_ORDER
    }

    grouped_bar_chart(
        categories=[
            "Small",
            "Medium",
            "Large",
        ],
        series=series,
        title=(
            "Detection Recall by "
            "Ground-Truth Object Size"
        ),
        ylabel="Recall",
        filename_stem=(
            "05_object_size_recall"
        ),
        figure_width=9.5,
    )


def create_raw_vs_tracked_plot():
    rows = read_csv(
        RESULTS_ROOT
        / "raw_vs_tracked_overall.csv"
    )

    lookup = {
        row["pipeline"]: row
        for row in rows
    }

    categories = [
        "Raw YOLOv8m",
        "YOLOv8m + ByteTrack",
    ]

    pipeline_order = [
        "raw_yolo",
        "yolo_bytetrack",
    ]

    series = {
        "Precision": [
            float(
                lookup[
                    pipeline
                ]["precision"]
            )
            for pipeline in pipeline_order
        ],
        "Recall": [
            float(
                lookup[
                    pipeline
                ]["recall"]
            )
            for pipeline in pipeline_order
        ],
        "F1": [
            float(
                lookup[
                    pipeline
                ]["f1"]
            )
            for pipeline in pipeline_order
        ],
    }

    grouped_bar_chart(
        categories=categories,
        series=series,
        title=(
            "Raw YOLOv8m Detection vs "
            "YOLOv8m + ByteTrack"
        ),
        ylabel="Score",
        filename_stem=(
            "06_raw_yolo_vs_bytetrack"
        ),
        figure_width=9.5,
    )


def main():
    print(
        "Creating DriveScene V1 final plots"
    )

    print(
        "=" * 72
    )

    create_overall_detector_plot()
    create_threshold_sweep_plot()
    create_timeofday_plot()
    create_class_plot()
    create_size_plot()
    create_raw_vs_tracked_plot()

    print()

    print(
        "Plot generation complete."
    )

    print(
        f"Output directory: {OUTPUT_DIR}"
    )


if __name__ == "__main__":
    main()