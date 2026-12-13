"""Support-scaled Gaussian noise for observed X coordinates of U children."""

from __future__ import annotations

import hashlib
import pickle

import numpy as np
import torch

from ._node_function import RandomNodeFunction


def graph_u_x_noise_seed(context, node_idx: int) -> int:
    """Derive a task/node stream without advancing any generation RNG."""
    state = (
        "graph_u_x_noise_v1",
        int(node_idx),
        torch.get_rng_state().numpy().tobytes(),
        np.random.get_state(),
        context.sampler.rng.bit_generator.state,
    )
    digest = hashlib.sha256(pickle.dumps(state, protocol=4)).digest()
    return int.from_bytes(digest[:8], byteorder="little")


class GraphUXNoiseNodeFunction(RandomNodeFunction):
    """Perturb X blocks before their converters and downstream propagation.

    The scale is fitted to the clean support rows at this stage of the node
    mechanism. Y blocks and unobserved coordinates are left untouched.
    """

    def __init__(self, context, feature_specs, *, noise_seed: int):
        super().__init__(context, feature_specs)
        self.noise_seed = noise_seed

    def _before_feature_conversion(self, x: torch.Tensor) -> torch.Tensor:
        if not hasattr(self, "graph_u_x_noise_std_"):
            n_support = self.context.fit_n_samples
            if n_support is None or not 0 < n_support <= len(x):
                raise ValueError("Graph-U X noise requires a valid support-row boundary")
            columns = []
            start = 0
            for name, converter in self.converters_.items():
                end = start + converter.get_n_features()
                if self.feature_specs[name].group == "x":
                    columns.extend(range(start, end))
                start = end
            self.graph_u_x_noise_columns_ = tuple(columns)
            self.graph_u_x_noise_std_ = x[:n_support, columns].std(dim=0, correction=0)
            self.graph_u_x_noise_generator_ = torch.Generator(device=x.device)
            self.graph_u_x_noise_generator_.manual_seed(self.noise_seed)
        columns = self.graph_u_x_noise_columns_
        if not columns:
            return x
        clean = x[:, columns]
        noise = torch.randn(
            clean.shape,
            dtype=x.dtype,
            device=x.device,
            generator=self.graph_u_x_noise_generator_,
        )
        result = x.clone()
        result[:, columns] = (
            clean + self.config.graph_u_x_noise_std_fraction * self.graph_u_x_noise_std_ * noise
        )
        return result
