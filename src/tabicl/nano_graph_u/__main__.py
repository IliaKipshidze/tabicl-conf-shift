"""CLI for the separate, paper-sized Nano-Graph-U experiment."""

from __future__ import annotations

import argparse

from tabicl.prior.graph_lib._config import PriorConfig

from .data import generate_dump
from .train import train_model


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m tabicl.nano_graph_u",
        description="Generate and train a paper-sized nanoTabPFN with Graph-U tasks.",
    )
    subcommands = parser.add_subparsers(dest="command", required=True)

    generate = subcommands.add_parser(
        "generate", help="Pre-generate Graph-U HDF5 batches"
    )
    generate.add_argument("--dump", required=True, help="New HDF5 dump path")
    generate.add_argument("--steps", type=int, default=2500)
    generate.add_argument("--batch-size", type=int, default=32)
    generate.add_argument("--seed", type=int, default=42)
    generate.add_argument("--n-jobs", type=int, default=1)
    generate.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Independent batches generated in parallel; --n-jobs stays 1 within each batch",
    )
    generate.add_argument("--rows", type=int, default=150)
    generate.add_argument("--features", type=int, default=5)
    generate.add_argument(
        "--x-noise-std-fraction", type=float, default=0.0,
        help=(
            "Gaussian noise SD relative to each clean support coordinate's SD in "
            "U's observed X children, before feature conversion; 0 disables it."
        ),
    )
    generate.add_argument("--min-train-size", type=float, default=0.3)
    generate.add_argument("--max-train-size", type=float, default=0.9)
    generate.add_argument(
        "--intervention-mode", choices=("affine", "support_pool"), default="affine",
        help="Apply the affine source shift, or resample final query U from support rows.",
    )
    generate.add_argument(
        "--pool-sampling", choices=("uniform", "gaussian", "mixed"), default="gaussian",
        help="Uniform, Gaussian, or equal per-task mixture: uniform and Gaussian widths 0.2n, 0.5n, 1.0n.",
    )
    generate.add_argument(
        "--pool-peak-percentile", type=float, default=75.0,
        help="Gaussian peak position from 0 to 100 percent through the support-row list.",
    )
    generate.add_argument(
        "--pool-std-fraction", type=float, default=0.1,
        help="Gaussian width as a positive fraction of the number of support rows.",
    )
    generate.add_argument(
        "--pool-mixed-std-fractions", nargs=3, type=float, default=(0.2, 0.5, 1.0),
        help="Three Gaussian widths for Mixed tasks; uniform and each width have 25%% probability.",
    )
    generate.add_argument(
        "--query-location", type=float, default=2.0,
        help="Affine-only query source location; sampled mode uses --query-location-mean.",
    )
    generate.add_argument(
        "--query-scale", type=float, default=1.5,
        help="Affine-only query source scale; sampled mode uses --query-scale-mean.",
    )
    generate.add_argument(
        "--shift-mode",
        choices=("fixed", "sampled"),
        default="fixed",
        help="For affine intervention: use fixed query parameters, or sample truncated normals per task.",
    )
    shift_defaults = PriorConfig()
    for parameter in ("scale", "location"):
        for statistic in ("mean", "std", "min", "max"):
            generate.add_argument(
                f"--query-{parameter}-{statistic}",
                type=float,
                default=getattr(shift_defaults, f"graph_u_query_{parameter}_{statistic}"),
                help=(
                    f"Sampled-mode query {parameter} {statistic}; "
                    "mean/std describe the normal before truncation."
                ),
            )
    generate.add_argument("--structure-mode", choices=("add_root",), default="add_root")
    generate.add_argument(
        "--graph-u-mode",
        choices=("confounding", "covariate"),
        default="confounding",
        help="Inject U into X and Y (confounding), or into X only (covariate).",
    )
    generate.add_argument("--max-attempts", type=int, default=1000)
    generate.add_argument("--force-gaussian", action="store_true")
    generate.add_argument(
        "--resume", action="store_true", help="Continue an interrupted dump"
    )

    train = subcommands.add_parser("train", help="Train the paper-sized Nano model")
    train.add_argument("--dump", required=True)
    train.add_argument("--checkpoint-dir", required=True)
    train.add_argument("--steps", type=int, default=2500)
    train.add_argument("--batch-size", type=int, default=32)
    train.add_argument("--seed", type=int, default=42)
    train.add_argument("--device", default="cuda")
    train.add_argument("--learning-rate", type=float, default=0.004)
    train.add_argument("--save-every", type=int, default=250)
    train.add_argument("--log-every", type=int, default=25)
    train.add_argument("--resume", action="store_true", help="Continue from latest.pt")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if args.command == "generate":
        prior_config = PriorConfig(
            graph_u_enabled=True,
            graph_u_structure_mode=args.structure_mode,
            graph_u_mode=args.graph_u_mode,
            graph_u_x_noise_std_fraction=args.x_noise_std_fraction,
            graph_u_intervention_mode=args.intervention_mode,
            graph_u_pool_sampling=args.pool_sampling,
            graph_u_pool_peak_percentile=args.pool_peak_percentile,
            graph_u_pool_std_fraction=args.pool_std_fraction,
            graph_u_pool_mixed_std_fractions=args.pool_mixed_std_fractions,
            graph_u_query_location=args.query_location,
            graph_u_query_scale=args.query_scale,
            graph_u_shift_mode=args.shift_mode,
            **{
                f"graph_u_query_{parameter}_{statistic}": getattr(
                    args, f"query_{parameter}_{statistic}"
                )
                for parameter in ("scale", "location")
                for statistic in ("mean", "std", "min", "max")
            },
            graph_u_force_gaussian=args.force_gaussian,
            graph_u_max_attempts=args.max_attempts,
            filter_unpredictable_graphs=True,
            filter_unpredictable_datasets=True,
            allow_act_warping=False,
        )
        generate_dump(
            args.dump,
            steps=args.steps,
            batch_size=args.batch_size,
            seed=args.seed,
            prior_config=prior_config,
            rows=args.rows,
            features=args.features,
            min_train_size=args.min_train_size,
            max_train_size=args.max_train_size,
            n_jobs=args.n_jobs,
            workers=args.workers,
            resume=args.resume,
        )
    elif args.command == "train":
        train_model(
            args.dump,
            args.checkpoint_dir,
            steps=args.steps,
            batch_size=args.batch_size,
            seed=args.seed,
            device=args.device,
            learning_rate=args.learning_rate,
            save_every=args.save_every,
            log_every=args.log_every,
            resume=args.resume,
        )


if __name__ == "__main__":
    main()
