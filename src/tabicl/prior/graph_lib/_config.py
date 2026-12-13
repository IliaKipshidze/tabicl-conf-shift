import argparse
import math
from dataclasses import asdict, dataclass
from numbers import Integral, Real
from typing import Literal


def str2bool(value):
    return value.lower() == "true"


# Shared defaults for CLI/metadata round trips. Fixed mode never samples these.
GRAPH_U_SAMPLING_DEFAULTS = {
    "graph_u_shift_mode": "fixed",
    "graph_u_query_scale_mean": 1.5,
    "graph_u_query_scale_std": 0.1,
    "graph_u_query_scale_min": 1.3,
    "graph_u_query_scale_max": 1.7,
    "graph_u_query_location_mean": 2.0,
    "graph_u_query_location_std": 0.15,
    "graph_u_query_location_min": 1.7,
    "graph_u_query_location_max": 2.3,
}

GRAPH_U_POOL_DEFAULTS = {
    "graph_u_intervention_mode": "affine",
    "graph_u_pool_sampling": "gaussian",
    "graph_u_pool_peak_percentile": 75.0,
    "graph_u_pool_std_fraction": 0.1,
}
GRAPH_U_POOL_MIXED_STD_FRACTIONS = (0.2, 0.5, 1.0)


def serialize_prior_config(config: "PriorConfig") -> dict:
    """Keep historical no-noise metadata stable; record enabled X noise explicitly."""
    values = asdict(config)
    if values["graph_u_x_noise_std_fraction"] == 0:
        del values["graph_u_x_noise_std_fraction"]
    widths = values["graph_u_pool_mixed_std_fractions"]
    if widths == GRAPH_U_POOL_MIXED_STD_FRACTIONS:
        del values["graph_u_pool_mixed_std_fractions"]
    else:
        values["graph_u_pool_mixed_std_fractions"] = list(widths)
    return values


@dataclass
class PriorConfig:
    """Configuration options for the prior."""

    add_gaussian_noise: bool = False
    use_node_feature_importance: bool = True
    use_node_importance: bool = True
    use_node_l2_norm: bool = True
    allow_act_warping: bool = False
    allow_kumaraswamy_warping: bool = True
    disallow_y_warping: bool = False
    # maximum number of discretization levels in random discretization function
    max_discretization_cardinality: int = 256
    filter_unpredictable_datasets: bool = False
    filter_unpredictable_graphs: bool = False
    min_n_nodes: int = 2
    max_n_nodes: int = 32
    cauchy_dag_offset: float = 0.0
    meta_sampling_mode: Literal['meta', 'local', 'global'] = 'meta'
    random_matrix_types: Literal['default', 'gaussian'] = 'default'
    fct_types: str = 'default'
    multi_fct_types: Literal['default', 'concat', 'agg'] = 'default'
    cat_modes: str = 'default'
    random_weights_types: Literal['simple', 'uniform'] = 'simple'
    subsample_feature_nodes: bool = True
    seq_lens_multiple_of: int = 1
    use_corrected_num_converters: bool = False
    use_corrected_cat_sizes: bool = False
    ensure_iid: bool = False
    remove_trivial_datasets: bool = False
    trivial_dataset_threshold: float = 0.05
    use_corrected_cat_meta_sampling: bool = False
    graph_u_enabled: bool = False
    graph_u_structure_mode: Literal["reject", "add_root"] = "reject"
    graph_u_mode: Literal["confounding", "covariate"] = "confounding"
    graph_u_intervention_mode: Literal["affine", "support_pool"] = "affine"
    graph_u_pool_sampling: Literal["uniform", "gaussian", "mixed"] = "gaussian"
    graph_u_pool_peak_percentile: float = 75.0
    graph_u_pool_std_fraction: float = 0.1
    graph_u_pool_mixed_std_fractions: tuple[float, float, float] = GRAPH_U_POOL_MIXED_STD_FRACTIONS
    graph_u_x_noise_std_fraction: float = 0.0
    graph_u_query_location: float = 0.0
    graph_u_query_scale: float = 1.0
    # In sampled mode these independent truncated normals replace fixed values.
    graph_u_shift_mode: Literal["fixed", "sampled"] = "fixed"
    graph_u_query_scale_mean: float = 1.5
    graph_u_query_scale_std: float = 0.1
    graph_u_query_scale_min: float = 1.3
    graph_u_query_scale_max: float = 1.7
    graph_u_query_location_mean: float = 2.0
    graph_u_query_location_std: float = 0.15
    graph_u_query_location_min: float = 1.7
    graph_u_query_location_max: float = 2.3
    graph_u_force_gaussian: bool = False
    graph_u_max_attempts: int = 1000

    def __post_init__(self) -> None:
        widths = self.graph_u_pool_mixed_std_fractions
        if (
            not isinstance(widths, (tuple, list))
            or len(widths) != 3
            or any(isinstance(width, bool) or not isinstance(width, Real) for width in widths)
        ):
            raise ValueError("graph_u_pool_mixed_std_fractions must contain three finite positive numbers")
        try:
            widths = tuple(float(width) for width in widths)
        except (OverflowError, ValueError) as exc:
            raise ValueError("graph_u_pool_mixed_std_fractions must contain three finite positive numbers") from exc
        if any(not math.isfinite(width) or width <= 0 for width in widths):
            raise ValueError("graph_u_pool_mixed_std_fractions must contain three finite positive numbers")
        self.graph_u_pool_mixed_std_fractions = widths
        value = self.graph_u_x_noise_std_fraction
        if isinstance(value, bool) or not isinstance(value, Real):
            raise ValueError("graph_u_x_noise_std_fraction must be a finite nonnegative real number")  # noqa: TRY004
        try:
            value = float(value)
        except (OverflowError, ValueError) as exc:
            raise ValueError("graph_u_x_noise_std_fraction must be a finite nonnegative real number") from exc
        if not math.isfinite(value) or value < 0:
            raise ValueError("graph_u_x_noise_std_fraction must be a finite nonnegative real number")
        if value > 0 and not self.graph_u_enabled:
            raise ValueError("graph_u_x_noise_std_fraction > 0 requires graph_u_enabled=True")
        self.graph_u_x_noise_std_fraction = value
        if not isinstance(self.graph_u_intervention_mode, str) or self.graph_u_intervention_mode not in {
            "affine", "support_pool"
        }:
            raise ValueError("graph_u_intervention_mode must be 'affine' or 'support_pool'")
        if not isinstance(self.graph_u_pool_sampling, str) or self.graph_u_pool_sampling not in {
            "uniform", "gaussian", "mixed"
        }:
            raise ValueError("graph_u_pool_sampling must be 'uniform', 'gaussian' or 'mixed'")
        for name in ("graph_u_pool_peak_percentile", "graph_u_pool_std_fraction"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Real):
                raise ValueError(f"{name} must be a finite real number")  # noqa: TRY004
            try:
                value = float(value)
            except (OverflowError, ValueError) as exc:
                raise ValueError(f"{name} must be a finite real number") from exc
            if not math.isfinite(value):
                raise ValueError(f"{name} must be a finite real number")
            setattr(self, name, value)
        if not 0 <= self.graph_u_pool_peak_percentile <= 100:
            raise ValueError("graph_u_pool_peak_percentile must lie between 0 and 100")
        if self.graph_u_pool_std_fraction <= 0:
            raise ValueError("graph_u_pool_std_fraction must be positive")
        if not isinstance(self.graph_u_shift_mode, str) or self.graph_u_shift_mode not in {"fixed", "sampled"}:
            raise ValueError("graph_u_shift_mode must be 'fixed' or 'sampled'")
        for parameter in ("scale", "location"):
            prefix = f"graph_u_query_{parameter}"
            mean, std, lower, upper = (
                getattr(self, f"{prefix}_{suffix}") for suffix in ("mean", "std", "min", "max")
            )
            if not all(math.isfinite(value) for value in (mean, std, lower, upper)):
                raise ValueError(f"{prefix} sampling parameters must be finite")
            if std <= 0:
                raise ValueError(f"{prefix}_std must be positive")
            if not lower < upper:
                raise ValueError(f"{prefix}_min must be less than {prefix}_max")
            if not lower <= mean <= upper:
                raise ValueError(f"{prefix}_mean must lie within its sampling bounds")
            if parameter == "scale" and lower <= 0:
                raise ValueError("graph_u_query_scale_min must be positive")
        if not isinstance(self.graph_u_mode, str) or self.graph_u_mode not in {
            "confounding", "covariate"
        }:
            raise ValueError("graph_u_mode must be 'confounding' or 'covariate'")
        if not isinstance(self.graph_u_structure_mode, str) or (
            self.graph_u_structure_mode not in {"reject", "add_root"}
        ):
            raise ValueError(
                "graph_u_structure_mode must be 'reject' or 'add_root', got "
                f"{self.graph_u_structure_mode!r}"
            )
        if not math.isfinite(self.graph_u_query_location):
            raise ValueError("graph_u_query_location must be finite")
        if not math.isfinite(self.graph_u_query_scale) or self.graph_u_query_scale <= 0:
            raise ValueError("graph_u_query_scale must be finite and positive")
        if not isinstance(self.graph_u_max_attempts, Integral) or isinstance(
                self.graph_u_max_attempts, bool
        ):
            raise TypeError("graph_u_max_attempts must be an integer")
        if self.graph_u_max_attempts <= 0:
            raise ValueError("graph_u_max_attempts must be positive")
        self.graph_u_max_attempts = int(self.graph_u_max_attempts)
        if self.graph_u_enabled:
            if self.graph_u_mode == "covariate" and self.graph_u_structure_mode != "add_root":
                raise ValueError("graph_u_mode='covariate' requires graph_u_structure_mode='add_root'")
            minimum_nodes = 2 if self.graph_u_structure_mode == "add_root" else 3
            if self.max_n_nodes < minimum_nodes:
                raise ValueError(
                    f"Graph-U structure mode {self.graph_u_structure_mode!r} requires "
                    f"max_n_nodes >= {minimum_nodes}"
                )
        if self.graph_u_enabled and self.ensure_iid:
            raise ValueError(
                "Graph-U does not currently support ensure_iid=True because the "
                "extra graph pass resamples root-level mechanisms"
            )

    @staticmethod
    def from_args(args) -> "PriorConfig":
        return PriorConfig(add_gaussian_noise=args.graph_noise,
                           use_node_feature_importance=args.use_node_feature_importance,
                           use_node_importance=args.use_node_importance,
                           use_node_l2_norm=args.use_node_l2_norm,
                           allow_act_warping=args.allow_act_warping,
                           filter_unpredictable_datasets=args.filter_unpredictable_datasets,
                           filter_unpredictable_graphs=args.filter_unpredictable_graphs,
                           min_n_nodes=args.min_n_nodes,
                           max_n_nodes=args.max_n_nodes,
                           cauchy_dag_offset=args.cauchy_dag_offset,
                           meta_sampling_mode=args.meta_sampling_mode,
                           random_matrix_types=args.random_matrix_types,
                           fct_types=args.fct_types,
                           multi_fct_types=args.multi_fct_types,
                           cat_modes=args.cat_modes,
                           random_weights_types=args.random_weights_types,
                           subsample_feature_nodes=args.subsample_feature_nodes,
                           allow_kumaraswamy_warping=args.allow_kumaraswamy_warping,
                           disallow_y_warping=args.disallow_y_warping,
                           seq_lens_multiple_of=args.seq_lens_multiple_of,
                           use_corrected_num_converters=args.use_corrected_num_converters,
                           use_corrected_cat_sizes=args.use_corrected_cat_sizes,
                           ensure_iid=args.ensure_iid,
                           remove_trivial_datasets=args.remove_trivial_datasets,
                           trivial_dataset_threshold=args.trivial_dataset_threshold,
                           use_corrected_cat_meta_sampling=args.use_corrected_cat_meta_sampling,
                           graph_u_enabled=getattr(args, "graph_u_enabled", False),
                           graph_u_structure_mode=getattr(args, "graph_u_structure_mode", "reject"),
                           graph_u_mode=getattr(args, "graph_u_mode", "confounding"),
                           graph_u_query_location=getattr(args, "graph_u_query_location", 0.0),
                           graph_u_query_scale=getattr(args, "graph_u_query_scale", 1.0),
                           graph_u_force_gaussian=getattr(args, "graph_u_force_gaussian", False),
                           graph_u_max_attempts=getattr(args, "graph_u_max_attempts", 1000),
                           graph_u_x_noise_std_fraction=getattr(args, "graph_u_x_noise_std_fraction", 0.0),
                           graph_u_pool_mixed_std_fractions=getattr(
                               args, "graph_u_pool_mixed_std_fractions", GRAPH_U_POOL_MIXED_STD_FRACTIONS
                           ),
                           **{
                               name: getattr(args, name, default)
                               for name, default in {
                                   **GRAPH_U_SAMPLING_DEFAULTS, **GRAPH_U_POOL_DEFAULTS
                               }.items()
                           })

    @staticmethod
    def add_args_to_parser(parser: argparse.ArgumentParser):
        parser.add_argument(
            "--graph_u_pool_mixed_std_fractions", nargs=3, type=float,
            default=GRAPH_U_POOL_MIXED_STD_FRACTIONS,
            help="Three Gaussian widths for Mixed tasks; uniform and each width have 25%% probability.",
        )
        parser.add_argument(
            "--graph_noise",
            default=False,
            type=str2bool,
            help="Whether to add Gaussian noise to the nodes of DAG when using graph_scm prior",
        )
        parser.add_argument(
            "--use_node_feature_importance",
            default=True,
            type=str2bool,
            help="Whether to sample random feature importances on nodes when using the graph_scm prior",
        )
        parser.add_argument(
            "--use_node_importance",
            default=True,
            type=str2bool,
            help="Whether to sample random node importances when using the graph_scm prior",
        )
        parser.add_argument(
            "--use_node_l2_norm",
            default=True,
            type=str2bool,
            help="Whether to L2-normalize the features on the node when using the graph_scm prior",
        )
        parser.add_argument(
            "--allow_act_warping",
            default=False,
            type=str2bool,
            help="Whether to include random activations as a numerical feature warping method in the graph_scm prior",
        )
        parser.add_argument(
            "--allow_kumaraswamy_warping",
            default=True,
            type=str2bool,
            help="Whether to include Kumaraswamy warping in the graph_scm prior",
        )
        parser.add_argument(
            "--disallow_y_warping",
            default=False,
            type=str2bool,
            help="Whether to exclude warping on y",
        )
        parser.add_argument(
            "--filter_unpredictable_datasets",
            default=False,
            type=str2bool,
            help="Whether to remove datasets from the prior where a simple ExtraTrees is not better than a dummy model",
        )
        parser.add_argument(
            "--filter_unpredictable_graphs",
            default=False,
            type=str2bool,
            help="Whether to filter graphs from the prior where y is independent of x",
        )
        parser.add_argument(
            "--min_n_nodes",
            default=2,
            type=int,
            help="Minimum number of nodes in the causal graph",
        )
        parser.add_argument(
            "--max_n_nodes",
            default=32,
            type=int,
            help="Maximum number of nodes in the causal graph",
        )
        parser.add_argument(
            "--cauchy_dag_offset",
            default=0.0,
            type=float,
            help="Offset for node density calculation in Cauchy DAG, default=0.0. "
                 "Larger values will generate denser graphs on average.",
        )
        parser.add_argument(
            "--meta_sampling_mode",
            default="meta",
            type=str,
            help="One of 'meta' (default), 'local' (will always sample iid stuff), "
                 "'global' (will always sample the same thing)"
        )
        parser.add_argument(
            "--random_matrix_types",
            default="default",
            type=str,
            help="Which types of random matrix to sample ('default' or 'gaussian' for only gaussian)"
        )
        parser.add_argument(
            "--fct_types",
            default="default",
            type=str,
            help="Which types of functions to sample ('default', 'tabpfnv2' for only NN/Tree/Discretization)"
        )
        parser.add_argument(
            "--multi_fct_types",
            default="default",
            type=str,
            help="Which types of multi-functions to sample ('default' for both, 'concat', 'agg')"
        )
        parser.add_argument(
            "--cat_modes",
            default="default",
            type=str,
            help="Which categorical discretization modes to use ('default', 'neighbor', 'softmax', 'neighbor_id', "
                 "'neighbor_disc', 'neighbor_func', 'neighbor_int', 'softmax_id', 'softmax_disc', 'softmax_int')"
        )
        parser.add_argument(
            "--random_weights_types",
            default="simple",
            type=str,
            help="Which types of random weights to sample ('simple' or 'uniform')"
        )
        parser.add_argument(
            "--subsample_feature_nodes",
            default=True,
            type=str2bool,
            help="Whether to sample a subset of nodes such that features can only be placed on those nodes",
        )
        parser.add_argument(
            "--seq_lens_multiple_of",
            default=1,
            type=int,
            help="Sequence lengths are rounded to multiples of this number",
        )
        parser.add_argument(
            "--use_corrected_num_converters",
            default=False,
            type=str2bool,
            help="Whether to apply warping to the column output instead of the propagated node values",
        )
        parser.add_argument(
            "--use_corrected_cat_sizes",
            default=False,
            type=str2bool,
            help="Whether to allow larger categorical cardinalities than 9",
        )
        parser.add_argument(
            "--ensure_iid",
            default=False,
            type=str2bool,
            help="Whether to ensure that the data is IID by first fitting all the transforms on a separate forward pass.",
        )
        parser.add_argument(
            "--remove_trivial_datasets",
            default=False,
            type=str2bool,
            help="Whether to remove datasets from the prior where a simple ExtraTrees is almost perfect",
        )
        parser.add_argument(
            "--trivial_dataset_threshold",
            default=0.05,
            type=float,
            help="If remove_trivial_dataset=True, datasets are filtered if the extratrees RMSE is below the threshold times the dummy RMSE",
        )
        parser.add_argument(
            "--use_corrected_cat_meta_sampling",
            default=False,
            type=str2bool,
            help="Whether to use the corrected meta-sampling for categoricals.",
        )
        parser.add_argument(
            "--graph_u_enabled",
            default=False,
            type=str2bool,
            help="Whether to select or insert and shift one hidden root in graph_scm tasks.",
        )
        parser.add_argument(
            "--graph_u_structure_mode",
            default="reject",
            choices=("reject", "add_root"),
            help=(
                "How to obtain U: reject ordinary DAGs without a hidden confounder, "
                "or add a new hidden root using graph_u_mode."
            ),
        )
        parser.add_argument(
            "--graph_u_mode",
            default="confounding",
            choices=("confounding", "covariate"),
            help=(
                "Injected root edges: 'confounding' adds U->X and U->Y; "
                "'covariate' adds U->X only (requires add_root)."
            ),
        )
        parser.add_argument(
            "--graph_u_query_location",
            default=0.0,
            type=float,
            help="Affine-only location added to the selected hidden root's query source samples.",
        )
        parser.add_argument(
            "--graph_u_x_noise_std_fraction",
            default=0.0,
            type=float,
            help=(
                "Gaussian noise SD relative to each X-producing latent coordinate's clean support SD "
                "in direct children of hidden U; zero disables noise. Requires Graph-U."
            ),
        )
        parser.add_argument(
            "--graph_u_intervention_mode",
            default="affine",
            choices=("affine", "support_pool"),
            help="Shift query source samples with an affine transform, or resample final U from support rows.",
        )
        parser.add_argument(
            "--graph_u_pool_sampling",
            default="gaussian",
            choices=("uniform", "gaussian", "mixed"),
            help=("Support-pool row probabilities: uniform, Gaussian, or an equal task-level "
                  "mixture of uniform and Gaussian widths 0.2n, 0.5n and 1.0n."),
        )
        parser.add_argument(
            "--graph_u_pool_peak_percentile",
            default=75.0,
            type=float,
            help="Gaussian peak position from 0 to 100 percent through the support-row list.",
        )
        parser.add_argument(
            "--graph_u_pool_std_fraction",
            default=0.1,
            type=float,
            help="Gaussian width as a positive fraction of the number of support rows.",
        )
        parser.add_argument(
            "--graph_u_query_scale",
            default=1.0,
            type=float,
            help="Affine-only positive scale applied to the selected hidden root's query source samples.",
        )
        parser.add_argument(
            "--graph_u_shift_mode",
            default="fixed",
            choices=("fixed", "sampled"),
            help=(
                "For affine intervention: use fixed shift values, or draw independent "
                "truncated-normal scale/location values once per task."
            ),
        )
        for name, default in GRAPH_U_SAMPLING_DEFAULTS.items():
            if name == "graph_u_shift_mode":
                continue
            parser.add_argument(
                f"--{name}", default=default, type=float,
                help=(
                    "Truncated-normal parameter used only when graph_u_shift_mode=sampled. "
                    "The std is for the underlying normal before truncation."
                ),
            )
        parser.add_argument(
            "--graph_u_force_gaussian",
            default=False,
            type=str2bool,
            help=(
                "Whether the selected hidden root must use a Gaussian base source "
                "instead of the usual randomly selected source family."
            ),
        )
        parser.add_argument(
            "--graph_u_max_attempts",
            default=1000,
            type=int,
            help="Maximum graph or dataset attempts used to produce a valid Graph-U task.",
        )

