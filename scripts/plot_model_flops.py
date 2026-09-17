from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import hydra
import matplotlib.pyplot as plt
import numpy as np
import rootutils
import torch
from hydra import compose
from hydra import initialize
from hydra.core.global_hydra import GlobalHydra
from matplotlib.lines import Line2D
from omegaconf import open_dict
from torch.profiler import ProfilerActivity
from torch.profiler import profile

rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)

from src.callbacks.flops_profiler_callback import FlopsProfilerCallback  # noqa: E402
from src.models.audio_jepa_module import AudioJEPAModule  # noqa: E402
from src.models.best_rq2_module import BestRQ2Module  # noqa: E402
from src.models.best_rq3_module import BestRQ3Module  # noqa: E402
from src.models.best_rq_module import BestRQModule  # noqa: E402
from src.models.rqa_jepa_module import RQAJEPAModule  # noqa: E402


DEFAULT_MODELS = [
    "audio_jepa",
    "best_rq",
    "best_rq2",
    "best_rq3",
    "rqa_jepa",
]
DEFAULT_METRICS = [
    "fwd+bwd",
    "fwd only",
    "fwd only (no mask)",
    "inference",
]
COLORS = {
    "audio_jepa": "#1f77b4",
    "best_rq": "#ff7f0e",
    "best_rq2": "#2ca02c",
    "best_rq3": "#d62728",
    "rqa_jepa": "#9467bd",
}
LINESTYLES = {
    "fwd+bwd": "-",
    "fwd only": "--",
    "fwd only (no mask)": "-.",
    "inference": ":",
}
PLOTLY_DASHES = {
    "fwd+bwd": "solid",
    "fwd only": "dash",
    "fwd only (no mask)": "dashdot",
    "inference": "dot",
}
MARKERS = {
    "fwd+bwd": "o",
    "fwd only": "s",
    "fwd only (no mask)": "D",
    "inference": "^",
}
PLOTLY_SYMBOLS = {
    "fwd+bwd": "circle",
    "fwd only": "square",
    "fwd only (no mask)": "diamond",
    "inference": "triangle-up",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compute model FLOPs curves and export PNG/HTML/JSON plots."
    )
    parser.add_argument(
        "--data",
        default="audioset",
        help="Hydra data config name to compose. Default: audioset",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=DEFAULT_MODELS,
        help="Model config names to profile.",
    )
    parser.add_argument(
        "--min-seconds",
        type=int,
        default=1,
        help="Minimum input duration in seconds. Default: 1",
    )
    parser.add_argument(
        "--max-seconds",
        type=int,
        default=10,
        help="Maximum input duration in seconds. Default: 10",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=1,
        help="Synthetic batch size for FLOPs profiling. Default: 1",
    )
    parser.add_argument(
        "--output-prefix",
        default="flops_plot",
        help=(
            "Output file prefix. Produces '<prefix>.png', '<prefix>.html', "
            "and '<prefix>.json'."
        ),
    )
    return parser.parse_args()


def instantiate_model(
    model_name: str,
    data_name: str,
) -> tuple[torch.nn.Module, SimpleNamespace]:
    GlobalHydra.instance().clear()
    with initialize(version_base="1.3", config_path="../configs"):
        cfg = compose(
            config_name="train.yaml",
            overrides=[f"model={model_name}", f"data={data_name}", "trainer=cpu"],
        )

    with open_dict(cfg):
        cfg.extras.print_config = False
        cfg.extras.enforce_tags = False
        cfg.logger = None
        cfg.data.num_workers = 0
        cfg.data.pin_memory = False
        cfg.train = False
        cfg.test = False

    model = hydra.utils.instantiate(cfg.model)
    trainer = SimpleNamespace(
        datamodule=SimpleNamespace(target_sample_rate=cfg.data.target_sample_rate)
    )
    return model, trainer


def run_predictor_no_mask(
    model: Any,
    predictor_input: torch.Tensor,
    grid_size: tuple[int, int],
) -> torch.Tensor:
    if model.predictor.pos_embed_type == "rope":
        return model.predictor(predictor_input, pos_ids=None, grid_size=grid_size)
    return model.predictor(predictor_input, add_pos_embed=False)


def no_mask_forward(model: torch.nn.Module, waveform: torch.Tensor) -> torch.Tensor:
    if isinstance(model, RQAJEPAModule):
        patches, grid_size = model._process_audio(waveform)
        student_out = model.student(patches, grid_size=grid_size)
        predictor_input = model.predictor_input_proj(student_out)
        pred_out = run_predictor_no_mask(model, predictor_input, grid_size)
        teacher_out = model.teacher(patches, grid_size=grid_size)
        return pred_out.sum() + teacher_out.sum()

    if isinstance(model, AudioJEPAModule):
        patches, grid_size = model._process_audio(waveform)
        student_out = model.student(patches, grid_size=grid_size)
        predictor_input = model.predictor_input_proj(student_out)
        pred_out = run_predictor_no_mask(model, predictor_input, grid_size)
        teacher_out = model.teacher(patches, grid_size=grid_size)
        return pred_out.sum() + teacher_out.sum()

    if isinstance(model, BestRQ2Module):
        patches, grid_size = model._process_audio(waveform)
        encoder_out = model.encoder(patches, grid_size=grid_size)
        predictor_input = model.predictor_input_proj(encoder_out)
        pred_out = run_predictor_no_mask(model, predictor_input, grid_size)
        return pred_out.sum()

    if isinstance(model, BestRQ3Module):
        if waveform.ndim == 2:
            waveform = waveform.unsqueeze(1)
        _, encoder_tokens, grid_size = model._process_waveform(waveform)
        encoder_out = model.encoder(encoder_tokens, grid_size=grid_size)
        predictor_input = model.predictor_input_proj(encoder_out)
        pred_out = run_predictor_no_mask(model, predictor_input, grid_size)
        return pred_out.sum()

    if isinstance(model, BestRQModule):
        patches, grid_size = model._process_audio(waveform)
        encoder_out = model.encoder(patches, grid_size=grid_size)
        return encoder_out.sum()

    raise TypeError(f"Unsupported model type: {type(model).__name__}")


def profile_no_mask_forward_flops(
    model: torch.nn.Module,
    trainer: SimpleNamespace,
    duration_seconds: float,
    batch_size: int,
) -> float:
    sample_rate = int(trainer.datamodule.target_sample_rate)
    dtype = next(model.parameters()).dtype
    waveform = torch.randn(
        batch_size,
        1,
        int(round(duration_seconds * sample_rate)),
        device=model.device,
        dtype=dtype,
    )

    was_training = model.training
    model.train()
    try:
        with profile(
            activities=[ProfilerActivity.CPU],
            record_shapes=True,
            with_flops=True,
        ) as prof:
            with torch.no_grad():
                no_mask_forward(model, waveform)
        return prof.key_averages().total_average().flops / 1e9
    finally:
        if was_training:
            model.train()
        else:
            model.eval()


def compute_series(
    models: list[str],
    durations: list[int],
    data_name: str,
    batch_size: int,
) -> dict[str, dict[str, list[float]]]:
    series: dict[str, dict[str, list[float]]] = {}

    for model_name in models:
        torch.manual_seed(0)
        np.random.seed(0)
        model_fwd_bwd, trainer_fwd_bwd = instantiate_model(model_name, data_name)
        model_fwd_only, trainer_fwd_only = instantiate_model(model_name, data_name)
        model_no_mask, trainer_no_mask = instantiate_model(model_name, data_name)

        model_series = {metric: [] for metric in DEFAULT_METRICS}
        for duration in durations:
            duration_seconds = float(duration)

            torch.manual_seed(0)
            np.random.seed(0)
            result = FlopsProfilerCallback(
                duration_seconds=duration_seconds,
                batch_size=batch_size,
                include_backward=True,
            )._collect_flops_hparams(
                trainer=trainer_fwd_bwd,
                pl_module=model_fwd_bwd,
            )
            model_series["fwd+bwd"].append(result["model/flops/train"] / 1e9)
            model_series["inference"].append(result["model/flops/inference"] / 1e9)

            torch.manual_seed(0)
            np.random.seed(0)
            result = FlopsProfilerCallback(
                duration_seconds=duration_seconds,
                batch_size=batch_size,
                include_backward=False,
            )._collect_flops_hparams(
                trainer=trainer_fwd_only,
                pl_module=model_fwd_only,
            )
            model_series["fwd only"].append(result["model/flops/train"] / 1e9)

            torch.manual_seed(0)
            np.random.seed(0)
            model_series["fwd only (no mask)"].append(
                profile_no_mask_forward_flops(
                    model=model_no_mask,
                    trainer=trainer_no_mask,
                    duration_seconds=duration_seconds,
                    batch_size=batch_size,
                )
            )

        series[model_name] = model_series

    return series


def write_png(
    output_path: Path,
    series: dict[str, dict[str, list[float]]],
    durations: list[int],
) -> None:
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, ax = plt.subplots(figsize=(12, 7.5))
    for model_name, metrics in series.items():
        for metric_name in DEFAULT_METRICS:
            ax.plot(
                durations,
                metrics[metric_name],
                color=COLORS[model_name],
                linestyle=LINESTYLES[metric_name],
                marker=MARKERS[metric_name],
                linewidth=2.0,
                markersize=5.8,
                alpha=0.95,
            )

    ax.set_yscale("log")
    ax.set_xlabel("Input Duration (seconds)", fontsize=12)
    ax.set_ylabel("GFLOPs (log scale)", fontsize=12)
    ax.set_title(
        f"Audio Embeddings Model Compute vs Input Duration ({durations[0]}s to {durations[-1]}s)",
        fontsize=14,
        pad=14,
    )
    ax.set_xticks(durations)
    ax.set_xlim(durations[0] - 0.25, durations[-1] + 0.25)
    ax.grid(True, which="both", linestyle=":", linewidth=0.7, alpha=0.7)

    model_handles = [
        Line2D([0], [0], color=COLORS[name], lw=3, label=name) for name in series
    ]
    metric_handles = [
        Line2D(
            [0],
            [0],
            color="#333333",
            lw=2.5,
            linestyle=LINESTYLES[name],
            marker=MARKERS[name],
            label=name,
        )
        for name in DEFAULT_METRICS
    ]
    legend1 = ax.legend(
        handles=model_handles,
        title="Model",
        loc="upper left",
        bbox_to_anchor=(1.02, 1.0),
    )
    ax.add_artist(legend1)
    ax.legend(
        handles=metric_handles,
        title="GFLOPs Type",
        loc="upper left",
        bbox_to_anchor=(1.02, 0.34),
    )
    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def write_html(
    output_path: Path,
    series: dict[str, dict[str, list[float]]],
    durations: list[int],
) -> None:
    traces = []
    for model_name, metrics in series.items():
        for metric_name in DEFAULT_METRICS:
            traces.append(
                {
                    "type": "scatter",
                    "mode": "lines+markers",
                    "name": f"{model_name} | {metric_name}",
                    "x": durations,
                    "y": metrics[metric_name],
                    "line": {
                        "color": COLORS[model_name],
                        "dash": PLOTLY_DASHES[metric_name],
                        "width": 2.8,
                    },
                    "marker": {
                        "symbol": PLOTLY_SYMBOLS[metric_name],
                        "size": 7,
                        "color": COLORS[model_name],
                    },
                    "hovertemplate": (
                        "Model: "
                        + model_name
                        + "<br>Type: "
                        + metric_name
                        + "<br>Duration: %{x}s<br>GFLOPs: %{y:.3f}<extra></extra>"
                    ),
                }
            )

    layout = {
        "title": {
            "text": (
                f"Audio Embeddings Model Compute vs Input Duration "
                f"({durations[0]}s to {durations[-1]}s)"
            )
        },
        "xaxis": {
            "title": "Input Duration (seconds)",
            "tickmode": "array",
            "tickvals": durations,
        },
        "yaxis": {"title": "GFLOPs (log scale)", "type": "log"},
        "template": "plotly_white",
        "hovermode": "closest",
        "legend": {
            "title": {"text": "Click traces to toggle"},
            "orientation": "v",
            "itemclick": "toggle",
            "itemdoubleclick": "toggleothers",
            "groupclick": "toggleitem",
        },
        "margin": {"l": 80, "r": 40, "t": 80, "b": 70},
    }

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Audio Embeddings GFLOPs Plot</title>
  <script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
  <style>
    body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; margin: 0; background: #ffffff; }}
    #plot {{ width: 100vw; height: 100vh; }}
  </style>
</head>
<body>
  <div id="plot"></div>
  <script>
    const traces = {json.dumps(traces)};
    const layout = {json.dumps(layout)};
    const config = {{responsive: true, displaylogo: false}};
    Plotly.newPlot('plot', traces, layout, config);
  </script>
</body>
</html>
"""
    output_path.write_text(html, encoding="utf-8")


def main() -> None:
    args = parse_args()
    if args.min_seconds <= 0:
        raise ValueError("--min-seconds must be > 0")
    if args.max_seconds < args.min_seconds:
        raise ValueError("--max-seconds must be >= --min-seconds")
    if args.batch_size <= 0:
        raise ValueError("--batch-size must be > 0")

    durations = list(range(args.min_seconds, args.max_seconds + 1))
    output_prefix = Path(args.output_prefix)
    output_prefix.parent.mkdir(parents=True, exist_ok=True)

    series = compute_series(
        models=args.models,
        durations=durations,
        data_name=args.data,
        batch_size=args.batch_size,
    )

    json_path = output_prefix.with_suffix(".json")
    png_path = output_prefix.with_suffix(".png")
    html_path = output_prefix.with_suffix(".html")

    json_path.write_text(json.dumps(series, indent=2), encoding="utf-8")
    write_png(output_path=png_path, series=series, durations=durations)
    write_html(output_path=html_path, series=series, durations=durations)

    print(f"Wrote {png_path}")
    print(f"Wrote {html_path}")
    print(f"Wrote {json_path}")


if __name__ == "__main__":
    main()
