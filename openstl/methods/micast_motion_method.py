"""Training wrapper for the history-constrained motion model."""

import torch
import torch.nn.functional as F

from openstl.methods.micast_base_method import MICastBaseMethod
from openstl.models.micast_motion import MICastMotion, compute_micast_motion_losses
from openstl.utils import print_log


class MICastMotionMethod(MICastBaseMethod):
    """Training wrapper for the history-constrained motion model."""

    def __init__(self, **kwargs):
        self.lambda_history_motion = float(
            kwargs.get("lambda_history_motion", 0.1)
        )
        super().__init__(**kwargs)
        self.version_label = "MI-Cast"

    def _build_model(self, **kwargs):
        version = str(
            kwargs.get(
                "micast_motion_version",
                "v6p2_history_constrained_inertial_advection",
            )
        ).lower()
        if version not in {
            "v6p2_history_constrained_inertial_advection",
            "v6p2",
            "micast_motion",
        }:
            raise ValueError(f"Unsupported MI-Cast P2 version: {version}.")
        model = MICastMotion(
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
        print_log(
            f"[{self.version_label}] params="
            f"{sum(parameter.numel() for parameter in model.parameters())} | "
            f"eiem={bool(kwargs.get('enable_evolution_memory', True))}"
        )
        return model

    def _losses(self, auxiliary, target: torch.Tensor):
        return compute_micast_motion_losses(
            auxiliary,
            target,
            lambda_evolution=self.lambda_evolution,
            lambda_history_motion=self.lambda_history_motion,
            smooth_l1_beta=self.smooth_l1_beta,
            lncc_scales=self.lncc_scales,
            lncc_window_size=self.lncc_window_size,
            motion_rain_threshold=self.motion_rain_threshold,
            lncc_eps=self.lncc_eps,
        )

    @staticmethod
    def _diagnostics(auxiliary, prefix: str):
        metrics = MICastBaseMethod._diagnostics(auxiliary, prefix)
        names = (
            "current_velocity_mean",
            "bulk_motion_mean",
            "local_motion_mean",
            "trend_motion_mean",
            "temporal_velocity_change_mean",
            "local_zero_mean_error",
            "fold_ratio",
            "jacobian_min",
            "jacobian_mean",
            "jacobian_std",
            "history_reconstruction_mse",
        )
        for name in names:
            metrics[f"{prefix}/{name}"] = auxiliary[name]
        return metrics

    @staticmethod
    def _p2_loss_metrics(losses, prefix: str):
        return {
            f"{prefix}/future_advection_loss": losses["motion_loss"],
            f"{prefix}/structured_motion_loss": losses[
                "structured_motion_loss"
            ],
            f"{prefix}/history_motion_loss": losses["history_motion_loss"],
            f"{prefix}/evolution_loss": losses["evolution_loss"],
        }

    def training_step(self, batch, batch_idx):
        batch_x, batch_y = batch
        prediction, auxiliary, losses = self._joint_forward(batch_x, batch_y)
        self.log(
            "train_loss",
            losses["loss"],
            on_step=True,
            on_epoch=True,
            prog_bar=True,
        )
        self.log_dict(
            {
                **self._p2_loss_metrics(losses, "train"),
                "train/forecast_mse": F.mse_loss(prediction, batch_y),
                **self._diagnostics(auxiliary, "train"),
            },
            on_step=False,
            on_epoch=True,
            sync_dist=True,
        )
        should_log = batch_idx == 0 and self.debug_log_interval > 0 and (
            self.current_epoch % self.debug_log_interval == 0
        )
        if should_log and (
            self._trainer is None or self.trainer.is_global_zero
        ):
            gate_summary = ""
            if "trend_gate_bulk_mean" in auxiliary:
                gate_summary = (
                    f" | gate_bulk={auxiliary['trend_gate_bulk_mean'].item():.3f}"
                    f" | gate_local={auxiliary['trend_gate_local_mean'].item():.3f}"
                    " | applied_trend="
                    f"{auxiliary['applied_trend_motion_mean'].item():.3f}px"
                )
            print_log(
                f"[{self.version_label}][Epoch {self.current_epoch:03d}] "
                f"total={losses['loss'].item():.6f} | "
                f"future={losses['motion_loss'].item():.6f} | "
                f"history={losses['history_motion_loss'].item():.6f} | "
                f"evolution={losses['evolution_loss'].item():.6f} | "
                f"current={auxiliary['current_velocity_mean'].item():.3f}px | "
                f"trend={auxiliary['trend_motion_mean'].item():.3f}px | "
                f"fold={auxiliary['fold_ratio'].item():.6f}"
                f"{gate_summary}"
            )
        return losses["loss"]

    def validation_step(self, batch, batch_idx):
        batch_x, batch_y = batch
        prediction, auxiliary, losses = self._joint_forward(batch_x, batch_y)
        midpoint = max(1, prediction.shape[1] // 2)
        self.log(
            "val_loss",
            losses["loss"],
            on_step=False,
            on_epoch=True,
            prog_bar=True,
            sync_dist=True,
        )
        self.log_dict(
            {
                **self._p2_loss_metrics(losses, "val"),
                "val_forecast_mse": F.mse_loss(prediction, batch_y),
                "val_advection_mse": F.mse_loss(
                    auxiliary["advection"], batch_y
                ),
                "val_mse_early": F.mse_loss(
                    prediction[:, :midpoint], batch_y[:, :midpoint]
                ),
                "val_mse_late": F.mse_loss(
                    prediction[:, midpoint:], batch_y[:, midpoint:]
                ),
                **self._diagnostics(auxiliary, "val"),
            },
            on_step=False,
            on_epoch=True,
            sync_dist=True,
        )
        self._accumulate_validation_csi(
            prediction, auxiliary["advection"], batch_y
        )
        return losses["loss"]


__all__ = ["MICastMotionMethod"]
