"""Training wrapper for MI-Cast."""

from openstl.methods.micast_motion_method import MICastMotionMethod
from openstl.models.micast import (
    MICast,
    compute_micast_losses,
)
from openstl.utils import print_log


class MICastMethod(MICastMotionMethod):
    """Training wrapper for MI-Cast."""

    def __init__(self, **kwargs):
        self.loss_mode = str(
            kwargs.get("loss_mode", "intensity_weighted_joint_mse")
        ).lower()
        self.lambda_reconstruction = float(
            kwargs.get("lambda_reconstruction", 1.0)
        )
        self.intensity_weight_alpha = float(
            kwargs.get("intensity_weight_alpha", 2.0)
        )
        self.intensity_weight_power = float(
            kwargs.get("intensity_weight_power", 2.0)
        )
        if self.loss_mode not in {
            "detached_residual",
            "joint_reconstruction",
            "intensity_weighted_joint_reconstruction",
            "intensity_weighted_joint_mse",
        }:
            raise ValueError(
                "loss_mode must be 'detached_residual', "
                "'joint_reconstruction', "
                "'intensity_weighted_joint_reconstruction', or "
                "'intensity_weighted_joint_mse', "
                f"got {self.loss_mode!r}."
            )
        if self.lambda_reconstruction < 0.0:
            raise ValueError("lambda_reconstruction must be non-negative.")
        if self.intensity_weight_alpha < 0.0:
            raise ValueError("intensity_weight_alpha must be non-negative.")
        if self.intensity_weight_power <= 0.0:
            raise ValueError("intensity_weight_power must be positive.")
        super().__init__(**kwargs)
        self.version_label = "MI-Cast"

    def _losses(self, auxiliary, target):
        return compute_micast_losses(
            auxiliary,
            target,
            lambda_evolution=self.lambda_evolution,
            lambda_history_motion=self.lambda_history_motion,
            smooth_l1_beta=self.smooth_l1_beta,
            lncc_scales=self.lncc_scales,
            lncc_window_size=self.lncc_window_size,
            motion_rain_threshold=self.motion_rain_threshold,
            lncc_eps=self.lncc_eps,
            loss_mode=self.loss_mode,
            lambda_reconstruction=self.lambda_reconstruction,
            intensity_weight_alpha=self.intensity_weight_alpha,
            intensity_weight_power=self.intensity_weight_power,
        )

    @staticmethod
    def _p2_loss_metrics(losses, prefix: str):
        metrics = MICastMotionMethod._p2_loss_metrics(losses, prefix)
        metrics[f"{prefix}/forecast_reconstruction_loss"] = losses[
            "forecast_reconstruction_loss"
        ]
        metrics[f"{prefix}/detached_evolution_loss"] = losses[
            "detached_evolution_loss"
        ]
        metrics[f"{prefix}/unweighted_reconstruction_loss"] = losses[
            "unweighted_forecast_reconstruction_loss"
        ]
        metrics[f"{prefix}/intensity_weighted_reconstruction_loss"] = losses[
            "intensity_weighted_reconstruction_loss"
        ]
        metrics[f"{prefix}/mean_intensity_weight"] = losses[
            "mean_intensity_weight"
        ]
        return metrics

    def _build_model(self, **kwargs):
        model = MICast(
            in_shape=kwargs.get("in_shape", [5, 1, 128, 128]),
            aft_seq_length=kwargs.get("aft_seq_length", 20),
            motion_dim=kwargs.get("motion_dim", 32),
            evolution_dim=kwargs.get("evolution_dim", 32),
            memory_dim=kwargs.get("memory_dim", 32),
            num_memory_trajectories=kwargs.get(
                "num_memory_trajectories", 8
            ),
            max_velocity_per_step=kwargs.get(
                "max_velocity_per_step", 2.0
            ),
            max_trend_change=kwargs.get("max_trend_change", 0.5),
            max_local_velocity=kwargs.get("max_local_velocity", 0.5),
            max_local_trend=kwargs.get("max_local_trend", 0.15),
            enable_motion_trend=kwargs.get("enable_motion_trend", True),
            enable_local_motion=kwargs.get("enable_local_motion", True),
            enable_adaptive_trend_gate=kwargs.get(
                "enable_adaptive_trend_gate", False
            ),
            trend_gate_hidden_dim=kwargs.get("trend_gate_hidden_dim", 8),
            trend_gate_initial_bias=kwargs.get(
                "trend_gate_initial_bias", -3.0
            ),
            trajectory_integration_steps=kwargs.get(
                "trajectory_integration_steps", 4
            ),
            local_smoothing_kernel=kwargs.get(
                "local_smoothing_kernel", 3
            ),
            max_intensity_correction=kwargs.get(
                "max_intensity_correction", 0.25
            ),
            memory_temperature=kwargs.get("memory_temperature", 0.25),
            initial_amplitude_bias=kwargs.get(
                "initial_amplitude_bias", -3.0
            ),
            enable_evolution_memory=kwargs.get(
                "enable_evolution_memory", True
            ),
        )
        motion_descriptors = tuple(model.motion_encoder.descriptor_names)
        evolution_descriptors = tuple(
            model.evolution_memory.history_encoder.descriptor_names
        ) if model.evolution_memory is not None else motion_descriptors
        expected_descriptors = ("last", "mean", "std", "trend", "recent")
        if (
            motion_descriptors != expected_descriptors
            or evolution_descriptors != expected_descriptors
        ):
            raise RuntimeError(
                "MI-Cast requires both history encoders to use "
                f"{expected_descriptors}, got motion={motion_descriptors}, "
                f"evolution={evolution_descriptors}."
            )
        loss_descriptions = {
            "detached_residual": "LNCC + SmoothL1 on detached residual",
            "joint_reconstruction": "LNCC + SmoothL1 on joint forecast",
            "intensity_weighted_joint_reconstruction": (
                "LNCC + intensity-weighted SmoothL1"
            ),
            "intensity_weighted_joint_mse": "LNCC + intensity-weighted MSE",
        }
        loss_description = loss_descriptions[self.loss_mode]
        print_log(
            f"[MI-Cast] substeps="
            f"{int(kwargs.get('trajectory_integration_steps', 4))} | "
            f"local_cap={float(kwargs.get('max_local_velocity', 0.5)):.3f}px | "
            f"local_trend_cap={float(kwargs.get('max_local_trend', 0.15)):.3f}px | "
            f"eiem={bool(kwargs.get('enable_evolution_memory', True))} | "
            f"loss={loss_description} | "
            f"params={sum(parameter.numel() for parameter in model.parameters())}"
        )
        return model

    @staticmethod
    def _diagnostics(auxiliary, prefix: str):
        metrics = MICastMotionMethod._diagnostics(auxiliary, prefix)
        for name in (
            "raw_velocity_mean",
            "integration_adjustment_mean",
            "trend_local_motion_mean",
            "applied_trend_motion_mean",
            "trend_gate_bulk_mean",
            "trend_gate_local_mean",
        ):
            metrics[f"{prefix}/{name}"] = auxiliary[name]
        for name, value in auxiliary.items():
            if name.startswith("fold_ratio_t") or name.startswith(
                "jacobian_min_t"
            ) or name.startswith("trend_gate_bulk_t") or name.startswith(
                "trend_gate_local_t"
            ) or name.startswith("applied_trend_motion_t"):
                metrics[f"{prefix}/{name}"] = value
        return metrics


__all__ = ["MICastMethod"]
