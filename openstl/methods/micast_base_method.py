"""Training wrapper for the motion and intensity branches."""

from typing import Sequence

import torch
import torch.nn.functional as F

from openstl.methods.base_method import Base_method
from openstl.models.micast_components import (
    MICastV6,
    compute_base_losses,
    csi_from_counts,
    radar_confusion_counts,
)
from openstl.utils import print_log


def _integer_list(values) -> Sequence[int]:
    if isinstance(values, int):
        return [int(values)]
    return [int(value) for value in values]


def _default_radar_protocol(dataname: str):
    name = str(dataname).lower()
    if "sevir" in name:
        return 255.0, 0.0, [16, 74, 133, 160, 181, 219]
    if "cikm" in name:
        return 95.0, -10.0, [20, 30, 35, 40]
    if "meteonet" in name:
        return 70.0, 0.0, [12, 18, 24, 32]
    return 90.0, 0.0, [20, 30, 35, 40]


def _threshold_name(value: float) -> str:
    return str(int(value)) if float(value).is_integer() else str(value).replace(".", "p")


class MICastBaseMethod(Base_method):
    """Shared training and validation logic."""

    def __init__(self, **kwargs):
        self.version_label = "MI-Cast"
        self.lambda_evolution = float(kwargs.get("lambda_evolution", 1.0))
        self.smooth_l1_beta = float(kwargs.get("smooth_l1_beta", 0.02))
        self.lncc_scales = _integer_list(kwargs.get("lncc_scales", [1, 2, 4]))
        self.lncc_window_size = int(kwargs.get("lncc_window_size", 9))
        self.motion_rain_threshold = float(
            kwargs.get("motion_rain_threshold", 0.01)
        )
        self.lncc_eps = float(kwargs.get("lncc_eps", 1e-5))
        self.debug_log_interval = int(kwargs.get("debug_log_interval", 1))
        default_scale, default_offset, default_thresholds = _default_radar_protocol(
            kwargs.get("dataname", "")
        )
        self.radar_value_scale = float(
            kwargs.get("radar_value_scale", default_scale)
        )
        self.radar_value_offset = float(
            kwargs.get("radar_value_offset", default_offset)
        )
        self.radar_metric_thresholds = tuple(
            float(value) for value in kwargs.get(
                "radar_metric_thresholds", default_thresholds
            )
        )
        if self.radar_value_scale <= 0:
            raise ValueError("radar_value_scale must be positive.")
        if not self.radar_metric_thresholds:
            raise ValueError("radar_metric_thresholds cannot be empty.")
        super().__init__(**kwargs)
        physical = torch.tensor(self.radar_metric_thresholds, dtype=torch.float64)
        normalized = (
            physical - self.radar_value_offset
        ) / self.radar_value_scale
        self.register_buffer(
            "_val_csi_thresholds", normalized, persistent=False
        )
        for branch in ("forecast", "advection"):
            for count in ("hits", "false_alarms", "misses"):
                self.register_buffer(
                    f"_val_{branch}_{count}",
                    torch.zeros_like(normalized),
                    persistent=False,
                )

    def _build_model(self, **kwargs):
        version = str(
            kwargs.get("micast_components_version", "v6_direct_advection_eiem")
        ).lower()
        if version not in {
            "v6_direct_advection_eiem",
            "v6",
            "micast_components",
        }:
            raise ValueError(f"Unsupported MI-Cast version: {version}.")
        model = MICastV6(
            in_shape=kwargs.get("in_shape", [5, 1, 128, 128]),
            aft_seq_length=kwargs.get("aft_seq_length", 20),
            motion_dim=kwargs.get("motion_dim", 32),
            evolution_dim=kwargs.get("evolution_dim", 32),
            lead_time_embed_dim=kwargs.get("lead_time_embed_dim", 32),
            memory_dim=kwargs.get("memory_dim", 32),
            num_memory_trajectories=kwargs.get(
                "num_memory_trajectories", 8
            ),
            max_increment_per_step=kwargs.get(
                "max_increment_per_step", 2.0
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
            f"eiem={bool(kwargs.get('enable_evolution_memory', True))} | "
            f"memory_trajectories={int(kwargs.get('num_memory_trajectories', 8))}"
        )
        return model

    def forward(self, batch_x, batch_y=None, **kwargs):
        future_steps = (
            batch_y.shape[1]
            if batch_y is not None
            else int(self.hparams.aft_seq_length)
        )
        return self.model(batch_x, future_steps=future_steps)

    def _losses(
        self,
        auxiliary,
        target: torch.Tensor,
    ):
        return compute_base_losses(
            auxiliary["advection"],
            auxiliary["intensity_correction"],
            target,
            lambda_evolution=self.lambda_evolution,
            smooth_l1_beta=self.smooth_l1_beta,
            lncc_scales=self.lncc_scales,
            lncc_window_size=self.lncc_window_size,
            motion_rain_threshold=self.motion_rain_threshold,
            lncc_eps=self.lncc_eps,
        )

    @staticmethod
    def _diagnostics(auxiliary, prefix: str):
        metrics = {
            f"{prefix}/incremental_motion_mean": auxiliary[
                "incremental_motion_mean"
            ],
            f"{prefix}/late_displacement_mean": auxiliary[
                "late_displacement_mean"
            ],
            f"{prefix}/correction_abs_mean": auxiliary[
                "correction_abs_mean"
            ],
            f"{prefix}/correction_ratio": auxiliary["correction_ratio"],
            f"{prefix}/clipped_fraction": auxiliary["clipped_fraction"],
        }
        if "memory_entropy" in auxiliary:
            metrics[f"{prefix}/memory_entropy"] = auxiliary[
                "memory_entropy"
            ].detach()
            usage = auxiliary["memory_usage"].detach()
            for index, value in enumerate(usage):
                metrics[f"{prefix}/memory_usage_{index:02d}"] = value
        return metrics

    def _joint_forward(self, batch_x: torch.Tensor, batch_y: torch.Tensor):
        prediction, auxiliary = self.model(
            batch_x,
            future_steps=batch_y.shape[1],
            return_auxiliary=True,
        )
        losses = self._losses(auxiliary, batch_y)
        return prediction, auxiliary, losses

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
                "train/motion_loss": losses["motion_loss"],
                "train/evolution_loss": losses["evolution_loss"],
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
            print_log(
                f"[{self.version_label}][Epoch {self.current_epoch:03d}] "
                f"total={losses['loss'].item():.6f} | "
                f"motion={losses['motion_loss'].item():.6f} | "
                f"evolution={losses['evolution_loss'].item():.6f} | "
                f"increment={auxiliary['incremental_motion_mean'].item():.3f}px | "
                f"late_disp={auxiliary['late_displacement_mean'].item():.3f}px | "
                f"correction={auxiliary['correction_abs_mean'].item():.4f} | "
                f"memory_entropy="
                f"{auxiliary.get('memory_entropy', prediction.new_zeros(())).item():.3f}"
            )
        return losses["loss"]

    def validation_step(self, batch, batch_idx):
        batch_x, batch_y = batch
        prediction, auxiliary, losses = self._joint_forward(batch_x, batch_y)
        midpoint = max(1, prediction.shape[1] // 2)
        metrics = {
            "val_motion_loss": losses["motion_loss"],
            "val_evolution_loss": losses["evolution_loss"],
            "val_forecast_mse": F.mse_loss(prediction, batch_y),
            "val_advection_mse": F.mse_loss(auxiliary["advection"], batch_y),
            "val_mse_early": F.mse_loss(
                prediction[:, :midpoint], batch_y[:, :midpoint]
            ),
            "val_mse_late": F.mse_loss(
                prediction[:, midpoint:], batch_y[:, midpoint:]
            ),
            **self._diagnostics(auxiliary, "val"),
        }
        self.log(
            "val_loss",
            losses["loss"],
            on_step=False,
            on_epoch=True,
            prog_bar=True,
            sync_dist=True,
        )
        self.log_dict(
            metrics,
            on_step=False,
            on_epoch=True,
            sync_dist=True,
        )
        self._accumulate_validation_csi(
            prediction, auxiliary["advection"], batch_y
        )
        return losses["loss"]

    def on_validation_epoch_start(self):
        for branch in ("forecast", "advection"):
            for count in ("hits", "false_alarms", "misses"):
                getattr(self, f"_val_{branch}_{count}").zero_()

    @torch.no_grad()
    def _accumulate_validation_csi(self, prediction, advection, target):
        for branch, values in (
            ("forecast", prediction),
            ("advection", advection),
        ):
            hits, false_alarms, misses = radar_confusion_counts(
                values.detach(), target.detach(), self._val_csi_thresholds
            )
            getattr(self, f"_val_{branch}_hits").add_(hits)
            getattr(self, f"_val_{branch}_false_alarms").add_(false_alarms)
            getattr(self, f"_val_{branch}_misses").add_(misses)

    @staticmethod
    def _distributed_sum(values: torch.Tensor) -> torch.Tensor:
        values = values.clone()
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            torch.distributed.all_reduce(values, op=torch.distributed.ReduceOp.SUM)
        return values

    def on_validation_epoch_end(self):
        branch_csi = {}
        for branch in ("forecast", "advection"):
            hits = self._distributed_sum(getattr(self, f"_val_{branch}_hits"))
            false_alarms = self._distributed_sum(
                getattr(self, f"_val_{branch}_false_alarms")
            )
            misses = self._distributed_sum(
                getattr(self, f"_val_{branch}_misses")
            )
            branch_csi[branch] = csi_from_counts(hits, false_alarms, misses)

        forecast_avg = branch_csi["forecast"].mean()
        advection_avg = branch_csi["advection"].mean()
        for index, physical_threshold in enumerate(self.radar_metric_thresholds):
            suffix = _threshold_name(physical_threshold)
            self.log(
                f"val_csi_{suffix}", branch_csi["forecast"][index],
                prog_bar=False, logger=True, sync_dist=False,
            )
            self.log(
                f"val_advection_csi_{suffix}", branch_csi["advection"][index],
                prog_bar=False, logger=True, sync_dist=False,
            )
        self.log(
            "val_avg_csi", forecast_avg,
            prog_bar=True, logger=True, sync_dist=False,
        )
        # Compatibility alias for validation logs.
        self.log(
            "val_csi_global", forecast_avg,
            prog_bar=False, logger=True, sync_dist=False,
        )
        self.log(
            "val_advection_avg_csi", advection_avg,
            prog_bar=False, logger=True, sync_dist=False,
        )
        self.log(
            "val_evolution_csi_gain", forecast_avg - advection_avg,
            prog_bar=False, logger=True, sync_dist=False,
        )
        if self._trainer is None or self.trainer.is_global_zero:
            per_threshold = " | ".join(
                f"CSI-{_threshold_name(threshold)}="
                f"{branch_csi['forecast'][index].item():.4f}"
                for index, threshold in enumerate(self.radar_metric_thresholds)
            )
            print_log(
                f"[{self.version_label}][Validation][Epoch {self.current_epoch:03d}] "
                f"Avg-CSI={forecast_avg.item():.4f} | "
                f"Advection-CSI={advection_avg.item():.4f} | "
                f"Evolution-Gain={(forecast_avg - advection_avg).item():+.4f} | "
                f"{per_threshold}"
            )


__all__ = ["MICastBaseMethod"]
