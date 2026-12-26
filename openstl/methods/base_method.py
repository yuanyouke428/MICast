import os
import json
import numpy as np
import torch
import torch.nn as nn
import os.path as osp
import lightning as l
from openstl.utils import print_log, check_dir
from openstl.core import get_optim_scheduler, timm_schedulers
from openstl.core import metric
from openstl.core.metrics import (
    HSS,
    radar_confusion_counts_by_time,
    radar_csi_from_counts,
)


def _default_radar_validation_protocol(args):
    """Return normalized-to-physical mapping and CSI thresholds.

    The mapping describes the tensors seen by a model, not the source file.
    It can always be overridden by ``radar_value_scale``,
    ``radar_value_offset`` and ``radar_metric_thresholds`` in a dataset config.
    """
    name = str(args.get('dataname', '')).lower()
    if 'sevir' in name:
        if bool(args.get('use_sevir_stats', True)):
            defaults = (47.54, 33.44, [16, 74, 133, 160, 181, 219])
        else:
            defaults = (255.0, 0.0, [16, 74, 133, 160, 181, 219])
    elif 'cikm' in name:
        defaults = (95.0, -10.0, [20, 30, 35, 40])
    elif 'meteonet' in name:
        defaults = (70.0, 0.0, [12, 18, 24, 32])
    elif 'shanghai' in name:
        defaults = (90.0, 0.0, [20, 30, 35, 40])
    else:
        defaults = (1.0, 0.0, [0.1, 0.25, 0.5])

    scale = float(args.get('radar_value_scale', defaults[0]))
    offset = float(args.get('radar_value_offset', defaults[1]))
    thresholds = args.get('radar_metric_thresholds', None)
    if thresholds is None:
        # Legacy dataset metadata often exposes metric_threshold as one
        # generic scalar (for example 0.2 on CIKM).  That value is not the
        # multi-threshold radar protocol and must not replace dataset defaults.
        legacy_thresholds = args.get('metric_threshold', None)
        if isinstance(legacy_thresholds, (list, tuple, np.ndarray)):
            thresholds = legacy_thresholds
        else:
            thresholds = defaults[2]
    elif isinstance(thresholds, (int, float, np.number)):
        # Accept an explicitly configured single-threshold radar experiment.
        thresholds = [thresholds]
    thresholds = tuple(float(value) for value in thresholds)
    if scale <= 0:
        raise ValueError('radar_value_scale must be positive.')
    if not thresholds:
        raise ValueError('radar_metric_thresholds cannot be empty.')
    return scale, offset, thresholds


def _radar_confusion_counts_torch(prediction, target, thresholds):
    """Compute additive CSI counts without a KxBxTxHxW allocation."""
    if prediction.shape != target.shape:
        raise ValueError(
            'Prediction and target shapes must match for validation CSI: '
            f'{tuple(prediction.shape)} != {tuple(target.shape)}.'
        )
    hits, false_alarms, misses = [], [], []
    for threshold in thresholds:
        pred_event = prediction >= threshold
        true_event = target >= threshold
        hits.append((pred_event & true_event).sum(dtype=torch.float64))
        false_alarms.append((pred_event & ~true_event).sum(dtype=torch.float64))
        misses.append((~pred_event & true_event).sum(dtype=torch.float64))
    return torch.stack(hits), torch.stack(false_alarms), torch.stack(misses)


def _csi_from_torch_counts(hits, false_alarms, misses):
    denominator = hits + false_alarms + misses
    return torch.where(
        denominator > 0,
        hits / denominator.clamp_min(1.0),
        torch.zeros_like(denominator),
    )


def _threshold_name(value):
    value = float(value)
    return str(int(value)) if value.is_integer() else str(value).replace('.', 'p')


class Base_method(l.LightningModule):

    def __init__(self, **args):
        super().__init__()

        if 'weather' in args['dataname'] or 'cikm' in args['dataname']:
            self.metric_list, self.spatial_norm = args['metrics'], True
            data_name = args.get('data_name', args.get('dataname', ''))
            self.channel_names = data_name if 'mv' in data_name else None
        else:
            self.metric_list, self.spatial_norm, self.channel_names = args['metrics'], False, None

        self.save_hyperparameters()
        self.model = self._build_model(**args)
        self.criterion = nn.MSELoss()
        self.test_outputs = []

        # Deterministic radar baselines share the exact same dataset-wide CSI
        # checkpoint protocol. Stochastic models whose validation objective is
        # a denoising loss can disable it explicitly with enable_val_csi=False.
        self.enable_val_csi = bool(
            args.get(
                'enable_val_csi',
                'radar_metrics' in self.metric_list,
            )
        )
        if self.enable_val_csi:
            scale, offset, physical_thresholds = (
                _default_radar_validation_protocol(args)
            )
            self.validation_radar_value_scale = scale
            self.validation_radar_value_offset = offset
            self.validation_radar_thresholds = physical_thresholds
            physical = torch.tensor(physical_thresholds, dtype=torch.float64)
            normalized = (physical - offset) / scale
            self.register_buffer(
                '_baseline_val_csi_thresholds', normalized, persistent=False
            )
            for count_name in ('hits', 'false_alarms', 'misses'):
                self.register_buffer(
                    f'_baseline_val_{count_name}',
                    torch.zeros_like(normalized),
                    persistent=False,
                )

    def _build_model(self):
        raise NotImplementedError

    def _add_lead_time_summaries(self, eval_res):
        """Summarize existing frame-wise CSI/LPIPS over configured leads."""
        ranges = self.hparams.get('lead_time_metric_ranges', None)
        if not ranges:
            return eval_res

        csi_frame_keys = sorted(
            key for key, value in eval_res.items()
            if key.startswith('csi_')
            and key.endswith('_frame')
            and 'pool' not in key
            and isinstance(value, (list, tuple, np.ndarray))
        )
        lpips_frames = eval_res.get('lpips_frame', None)

        for item in ranges:
            if len(item) != 3:
                raise ValueError(
                    "Each lead_time_metric_ranges item must be "
                    "[label, first_lead, last_lead]."
                )
            label, first_lead, last_lead = item
            label = str(label)
            start = int(first_lead) - 1
            stop = int(last_lead)
            if start < 0 or stop <= start:
                raise ValueError(f"Invalid lead-time range: {item!r}")

            segment_csi = []
            for key in csi_frame_keys:
                frame_values = np.asarray(eval_res[key], dtype=np.float64)
                if stop > frame_values.size:
                    raise ValueError(
                        f"Lead-time range {item!r} exceeds "
                        f"the {frame_values.size} predicted frames."
                    )
                value = float(frame_values[start:stop].mean())
                eval_res[f"{key[:-6]}_{label}"] = value
                segment_csi.append(value)

            if segment_csi:
                eval_res[f"avg_csi_{label}"] = float(
                    np.mean(segment_csi)
                )

            if lpips_frames is not None:
                frame_values = np.asarray(lpips_frames, dtype=np.float64)
                if stop > frame_values.size:
                    raise ValueError(
                        f"Lead-time range {item!r} exceeds "
                        f"the {frame_values.size} LPIPS frames."
                    )
                eval_res[f"lpips_{label}"] = float(
                    frame_values[start:stop].mean()
                )
        return eval_res

    def _sevir_global_csi_protocol(self):
        """Return physical and normalized thresholds for chunked SEVIR CSI."""
        physical = np.asarray(
            self.hparams.get(
                'radar_metric_thresholds', [16, 74, 133, 160, 181, 219]
            ),
            dtype=np.float64,
        )
        scale = float(self.hparams.get('radar_value_scale', 47.54))
        offset = float(self.hparams.get('radar_value_offset', 33.44))
        if scale <= 0:
            raise ValueError('radar_value_scale must be positive.')
        return physical, (physical - offset) / scale

    @staticmethod
    def _radar_threshold_suffix(value):
        value = float(value)
        return str(int(value)) if value.is_integer() else str(value).replace('.', 'p')

    def _apply_exact_sevir_csi(
        self, eval_res, count_sets, physical_thresholds, total_pixels_per_time
    ):
        """Replace chunk-averaged CSI and HSS with exact global-count metrics."""
        standard_hits, standard_false_alarms, standard_misses = count_sets['standard']
        standard_global = None
        for variant, counts in count_sets.items():
            hits, false_alarms, misses = counts
            csi_by_time = radar_csi_from_counts(hits, false_alarms, misses)
            csi_global = radar_csi_from_counts(
                hits.sum(axis=1),
                false_alarms.sum(axis=1),
                misses.sum(axis=1),
            )
            if variant == 'standard':
                key_prefix = 'csi_'
                average_key = 'avg_csi'
                standard_global = csi_global
            else:
                key_prefix = f'csi_{variant}_'
                average_key = f'avg_csi_{variant}'
            for index, threshold in enumerate(physical_thresholds):
                suffix = self._radar_threshold_suffix(threshold)
                eval_res[f'{key_prefix}{suffix}'] = float(csi_global[index])
                eval_res[f'{key_prefix}{suffix}_frame'] = (
                    csi_by_time[index].tolist()
                )
            eval_res[average_key] = float(csi_global.mean())

        pod_global = np.divide(
            standard_hits.sum(axis=1),
            standard_hits.sum(axis=1) + standard_misses.sum(axis=1),
            out=np.zeros(standard_hits.shape[0], dtype=np.float64),
            where=(standard_hits.sum(axis=1) + standard_misses.sum(axis=1)) > 0,
        )
        eval_res['pod'] = float(pod_global.mean())

        total_pixels = float(total_pixels_per_time)
        hss_by_time = HSS(
            standard_hits,
            standard_false_alarms,
            standard_misses,
            total_pixels
            - standard_hits
            - standard_false_alarms
            - standard_misses,
        )
        hits_overall = standard_hits.sum(axis=1)
        false_alarms_overall = standard_false_alarms.sum(axis=1)
        misses_overall = standard_misses.sum(axis=1)
        hss_global = HSS(
            hits_overall,
            false_alarms_overall,
            misses_overall,
            total_pixels * standard_hits.shape[1]
            - hits_overall
            - false_alarms_overall
            - misses_overall,
        )
        for index, threshold in enumerate(physical_thresholds):
            suffix = self._radar_threshold_suffix(threshold)
            eval_res[f'hss_{suffix}'] = float(hss_global[index])
            eval_res[f'hss_{suffix}_frame'] = hss_by_time[index].tolist()
        eval_res['avg_hss'] = float(hss_global.mean())

        print_log(
            '[SEVIR Exact Global CSI] ' + ' | '.join(
                f'CSI-{self._radar_threshold_suffix(threshold)}='
                f'{standard_global[index]:.4f}'
                for index, threshold in enumerate(physical_thresholds)
            ) + f' | Avg-CSI={standard_global.mean():.4f}'
        )
        return eval_res

    @staticmethod
    def _json_ready(value):
        if isinstance(value, np.ndarray):
            return value.tolist()
        if isinstance(value, np.generic):
            return value.item()
        if isinstance(value, dict):
            return {
                key: Base_method._json_ready(item)
                for key, item in value.items()
            }
        if isinstance(value, (list, tuple)):
            return [Base_method._json_ready(item) for item in value]
        return value

    def _save_test_metric_reports(self, folder_path, eval_res, eval_log):
        with open(osp.join(folder_path, 'test_results.txt'), 'w') as file:
            file.write("Final Test Results:\n" + eval_log + "\n")
        with open(
            osp.join(folder_path, 'test_metrics_full.json'),
            'w',
            encoding='utf-8',
        ) as file:
            json.dump(
                self._json_ready(eval_res),
                file,
                ensure_ascii=False,
                indent=2,
                sort_keys=True,
            )

    def configure_optimizers(self):
        optimizer, scheduler, by_epoch = get_optim_scheduler(
            self.hparams,
            self.hparams.epoch,
            self.model,
            self.hparams.steps_per_epoch
        )
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "epoch" if by_epoch else "step"
            },
        }

    def lr_scheduler_step(self, scheduler, metric):
        if any(isinstance(scheduler, sch) for sch in timm_schedulers):
            scheduler.step(epoch=self.current_epoch)
        else:
            if metric is None:
                scheduler.step()
            else:
                scheduler.step(metric)

    def forward(self, batch):
        NotImplementedError

    def training_step(self, batch, batch_idx):
        NotImplementedError

    def validation_step(self, batch, batch_idx):
        batch_x, batch_y = batch
        pred_y = self(batch_x, batch_y)
        loss = self.criterion(pred_y, batch_y)
        self.log(
            'val_loss', loss, on_step=False, on_epoch=True,
            prog_bar=True, sync_dist=True,
        )
        self._accumulate_baseline_validation_csi(pred_y, batch_y)
        return loss

    def on_validation_epoch_start(self):
        if not self.enable_val_csi:
            return
        for count_name in ('hits', 'false_alarms', 'misses'):
            getattr(self, f'_baseline_val_{count_name}').zero_()

    @torch.no_grad()
    def _accumulate_baseline_validation_csi(self, prediction, target):
        if not self.enable_val_csi:
            return
        hits, false_alarms, misses = _radar_confusion_counts_torch(
            prediction.detach(),
            target.detach(),
            self._baseline_val_csi_thresholds,
        )
        self._baseline_val_hits.add_(hits)
        self._baseline_val_false_alarms.add_(false_alarms)
        self._baseline_val_misses.add_(misses)

    @staticmethod
    def _distributed_sum(values):
        values = values.clone()
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            torch.distributed.all_reduce(values, op=torch.distributed.ReduceOp.SUM)
        return values

    def on_validation_epoch_end(self):
        if not self.enable_val_csi:
            return
        hits = self._distributed_sum(self._baseline_val_hits)
        false_alarms = self._distributed_sum(
            self._baseline_val_false_alarms
        )
        misses = self._distributed_sum(self._baseline_val_misses)
        csi = _csi_from_torch_counts(hits, false_alarms, misses)
        avg_csi = csi.mean()
        for index, threshold in enumerate(self.validation_radar_thresholds):
            self.log(
                f'val_csi_{_threshold_name(threshold)}',
                csi[index],
                prog_bar=False,
                logger=True,
                sync_dist=False,
            )
        self.log(
            'val_avg_csi', avg_csi,
            prog_bar=True, logger=True, sync_dist=False,
        )
        self.log(
            'val_csi_global', avg_csi,
            prog_bar=False, logger=True, sync_dist=False,
        )
        if self._trainer is None or self.trainer.is_global_zero:
            threshold_log = ' | '.join(
                f'CSI-{_threshold_name(threshold)}={csi[index].item():.4f}'
                for index, threshold in enumerate(
                    self.validation_radar_thresholds
                )
            )
            print_log(
                f'[Baseline Validation][Epoch {self.current_epoch:03d}] '
                f'Avg-CSI={avg_csi.item():.4f} | {threshold_log}'
            )

    def test_step(self, batch, batch_idx):
        batch_x, batch_y = batch
        pred_y = self(batch_x, batch_y)

        d_name = self.hparams.dataname.lower() if hasattr(self.hparams, 'dataname') else 'default'
        is_large_dataset = 'sevir' in d_name

        # Chunked evaluation for large datasets.
        if is_large_dataset:
            if not hasattr(self, 'temp_preds_buffer'):
                self.temp_preds_buffer = []
                self.temp_trues_buffer = []
                # Inputs are identical for every method.  Keep only chunk 0
                # (the same 200 samples retained for qualitative figures)
                # instead of writing the full SEVIR test input repeatedly.
                self.temp_inputs_buffer = []
                self.saved_chunks_info = []
                self.chunk_idx = 0
                self.chunk_size_limit = 200  # flush every 200 samples

            self.temp_preds_buffer.append(pred_y.cpu().numpy())
            self.temp_trues_buffer.append(batch_y.cpu().numpy())
            if self.chunk_idx == 0:
                self.temp_inputs_buffer.append(batch_x.cpu().numpy())

            current_samples = sum([x.shape[0] for x in self.temp_preds_buffer])

            if current_samples >= self.chunk_size_limit:
                self._save_current_chunk()

            return {'loss': 0}

        else:
            # Keep outputs in memory for smaller datasets.
            outputs = {
                'inputs': batch_x.cpu().numpy(),
                'preds': pred_y.cpu().numpy(),
                'trues': batch_y.cpu().numpy()
            }
            self.test_outputs.append(outputs)
            return outputs

    def _save_current_chunk(self):
        """Write buffered predictions and targets to disk and reset the buffers."""
        if not hasattr(self, 'temp_preds_buffer') or len(self.temp_preds_buffer) == 0:
            return

        p_chunk = np.concatenate(self.temp_preds_buffer, axis=0)
        t_chunk = np.concatenate(self.temp_trues_buffer, axis=0)
        chunk_size = p_chunk.shape[0]

        save_dir = osp.join(self.hparams.save_dir, 'temp_tensors')
        os.makedirs(save_dir, exist_ok=True)

        preds_path = osp.join(save_dir, f'preds_chunk_{self.chunk_idx}.npy')
        trues_path = osp.join(save_dir, f'trues_chunk_{self.chunk_idx}.npy')
        inputs_path = None

        np.save(preds_path, p_chunk)
        np.save(trues_path, t_chunk)

        # Only chunk 0 is retained after metric calculation, so saving inputs
        # for later chunks would create several GB of redundant files.
        if self.chunk_idx == 0 and self.temp_inputs_buffer:
            x_chunk = np.concatenate(self.temp_inputs_buffer, axis=0)
            if x_chunk.shape[0] != chunk_size:
                raise RuntimeError(
                    'SEVIR input/prediction chunk sizes do not match: '
                    f'{x_chunk.shape[0]} != {chunk_size}.')
            inputs_path = osp.join(save_dir, 'inputs_chunk_0.npy')
            np.save(inputs_path, x_chunk)

        self.saved_chunks_info.append({
            'preds_path': preds_path,
            'trues_path': trues_path,
            'inputs_path': inputs_path,
            'size': chunk_size
        })

        self.temp_preds_buffer = []
        self.temp_trues_buffer = []
        self.temp_inputs_buffer = []
        self.chunk_idx += 1

    def on_test_epoch_end(self):
        d_name = self.hparams.dataname.lower() if hasattr(self.hparams, 'dataname') else 'default'
        is_large_dataset = 'sevir' in d_name

        if is_large_dataset:
            if hasattr(self, 'temp_preds_buffer') and len(self.temp_preds_buffer) > 0:
                self._save_current_chunk()

            if not hasattr(self, 'saved_chunks_info') or len(self.saved_chunks_info) == 0:
                return

            print_log("\nStart calculating metrics from disk (Optimized I/O Mode)...")
            test_mean, test_std = 0.0, 1.0
            eval_res_list = []
            chunk_sizes = []
            total_pixels_per_time = 0.0
            physical_thresholds, normalized_thresholds = (
                self._sevir_global_csi_protocol()
            )
            exact_count_sets = {
                'standard': None,
                'pool4': None,
                'pool16': None,
            }

            # Evaluate each chunk and remove temporary files.
            for i, chunk_info in enumerate(self.saved_chunks_info):
                p_chunk = np.load(chunk_info['preds_path'])
                t_chunk = np.load(chunk_info['trues_path'])
                chunk_sizes.append(chunk_info['size'])
                total_pixels_per_time += p_chunk.shape[0] * int(
                    np.prod(p_chunk.shape[2:])
                )

                res, _ = metric(
                    p_chunk, t_chunk, test_mean, test_std,
                    metrics=self.metric_list, channel_names=self.channel_names,
                    spatial_norm=self.spatial_norm, threshold=self.hparams.get('metric_threshold', None),
                    dataset_name=self.hparams.dataname,
                    radar_value_scale=self.hparams.get('radar_value_scale', None),
                    radar_value_offset=self.hparams.get('radar_value_offset', None),
                    radar_metric_thresholds=self.hparams.get('radar_metric_thresholds', None)
                )
                eval_res_list.append(res)

                for variant, pool_size in (
                    ('standard', 1), ('pool4', 4), ('pool16', 16)
                ):
                    new_counts = radar_confusion_counts_by_time(
                        p_chunk,
                        t_chunk,
                        normalized_thresholds,
                        pool_size=pool_size,
                    )
                    if exact_count_sets[variant] is None:
                        exact_count_sets[variant] = [
                            values.copy() for values in new_counts
                        ]
                    else:
                        for accumulated, values in zip(
                            exact_count_sets[variant], new_counts
                        ):
                            accumulated += values

                # Keep the first chunk for visualization and remove the rest.
                if i != 0:
                    if os.path.exists(chunk_info['preds_path']): os.remove(chunk_info['preds_path'])
                    if os.path.exists(chunk_info['trues_path']): os.remove(chunk_info['trues_path'])
                else:
                    print_log(
                        "Chunk 0 (samples 0-199) is kept for visualization. "
                        "Saved prediction, truth and input at: "
                        f"{osp.dirname(chunk_info['preds_path'])}")

                print_log(
                    f"Metrics computed: Chunk {i + 1} / {len(self.saved_chunks_info)} (Size: {chunk_info['size']})")

            # Combine chunk metrics weighted by sample count.
            eval_res = {}
            total_samples = sum(chunk_sizes)
            for k in eval_res_list[0].keys():
                if isinstance(eval_res_list[0][k], list):
                    weighted_sum = np.sum([np.array(r[k]) * s for r, s in zip(eval_res_list, chunk_sizes)], axis=0)
                    eval_res[k] = (weighted_sum / total_samples).tolist()
                else:
                    weighted_sum = sum([r[k] * s for r, s in zip(eval_res_list, chunk_sizes)])
                    eval_res[k] = weighted_sum / total_samples

            eval_res = self._apply_exact_sevir_csi(
                eval_res,
                exact_count_sets,
                physical_thresholds,
                total_pixels_per_time,
            )

            eval_res = self._add_lead_time_summaries(eval_res)
            eval_log = " | ".join([f"{k}: {v:.4f}" for k, v in eval_res.items() if not isinstance(v, list)])
            self.eval_res_to_save = eval_res

            if self.trainer.is_global_zero:
                print_log("\n================ Final Metrics ================")
                print_log(eval_log)
                print_log("===============================================\n")

                folder_path = check_dir(osp.join(self.hparams.save_dir, 'saved'))
                np.save(osp.join(folder_path, 'metrics.npy'),
                        np.array([eval_res.get('mae', 0), eval_res.get('mse', 0)]))

                self._save_test_metric_reports(
                    folder_path, eval_res, eval_log
                )

            self.saved_chunks_info = []

        else:
            # In-memory evaluation for smaller datasets.
            if not self.test_outputs:
                return
            results_all = {}
            for k in self.test_outputs[0].keys():
                results_all[k] = np.concatenate([batch[k] for batch in self.test_outputs], axis=0)
            self.test_outputs = []

            eval_res, _ = metric(
                results_all['preds'], results_all['trues'],
                self.hparams.test_mean, self.hparams.test_std,
                metrics=self.metric_list, channel_names=self.channel_names,
                spatial_norm=self.spatial_norm, threshold=self.hparams.get('metric_threshold', None),
                dataset_name=self.hparams.dataname,
                radar_value_scale=self.hparams.get('radar_value_scale', None),
                radar_value_offset=self.hparams.get('radar_value_offset', None),
                radar_metric_thresholds=self.hparams.get('radar_metric_thresholds', None)
            )

            eval_res = self._add_lead_time_summaries(eval_res)
            eval_log = " | ".join([f"{k}: {v:.4f}" for k, v in eval_res.items() if not isinstance(v, list)])
            results_all['metrics'] = np.array([eval_res.get('mae', 0), eval_res.get('mse', 0)])
            self.eval_res_to_save = eval_res

            if self.trainer.is_global_zero:
                print_log("\n================ Final Metrics ================")
                print_log(eval_log)
                print_log("===============================================\n")
                folder_path = check_dir(osp.join(self.hparams.save_dir, 'saved'))
                for np_data in ['metrics', 'inputs', 'trues', 'preds']:
                    np.save(osp.join(folder_path, np_data + '.npy'), results_all[np_data])
                self._save_test_metric_reports(
                    folder_path, eval_res, eval_log
                )
