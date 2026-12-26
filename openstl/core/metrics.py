import numpy as np
import torch
import torch.nn as nn


def radar_confusion_counts_by_time(pred, true, thresholds, pool_size=1):
    """Return per-threshold, per-lead TP/FP/FN counts."""
    pred = np.asarray(pred)
    true = np.asarray(true)
    thresholds = np.asarray(thresholds, dtype=np.float64)
    if pred.shape != true.shape or pred.ndim < 2:
        raise ValueError(
            "pred and true must have matching shapes with a time dimension."
        )
    if thresholds.ndim != 1 or thresholds.size == 0:
        raise ValueError("thresholds must be a non-empty one-dimensional array.")

    steps = pred.shape[1]
    hits = np.zeros((thresholds.size, steps), dtype=np.float64)
    false_alarms = np.zeros_like(hits)
    misses = np.zeros_like(hits)
    reduce_axes = tuple(axis for axis in range(pred.ndim) if axis != 1)
    pool_size = int(pool_size)
    if pool_size < 1:
        raise ValueError("pool_size must be a positive integer.")
    for index, threshold in enumerate(thresholds):
        pred_event = pred >= threshold
        true_event = true >= threshold
        if pool_size > 1:
            pred_event = _apply_spatial_tolerance(
                pred_event.astype(np.float32), pool_size
            ) >= 0.5
            true_event = _apply_spatial_tolerance(
                true_event.astype(np.float32), pool_size
            ) >= 0.5
            # The legacy pooling helper flattens batch and time. Restore the
            # time axis so counts remain available per forecast lead.
            if pred.ndim == 5:
                pred_event = pred_event.reshape(
                    pred.shape[0], pred.shape[1], pred.shape[2],
                    pred_event.shape[-2], pred_event.shape[-1],
                )
                true_event = true_event.reshape(
                    true.shape[0], true.shape[1], true.shape[2],
                    true_event.shape[-2], true_event.shape[-1],
                )
            elif pred.ndim == 4:
                pred_event = pred_event.reshape(
                    pred.shape[0], pred.shape[1],
                    pred_event.shape[-2], pred_event.shape[-1],
                )
                true_event = true_event.reshape(
                    true.shape[0], true.shape[1],
                    true_event.shape[-2], true_event.shape[-1],
                )
        hits[index] = np.sum(
            pred_event & true_event, axis=reduce_axes, dtype=np.int64
        )
        false_alarms[index] = np.sum(
            pred_event & ~true_event, axis=reduce_axes, dtype=np.int64
        )
        misses[index] = np.sum(
            ~pred_event & true_event, axis=reduce_axes, dtype=np.int64
        )
    return hits, false_alarms, misses


def radar_csi_from_counts(hits, false_alarms, misses):
    """Compute CSI from matching additive count arrays."""
    hits = np.asarray(hits, dtype=np.float64)
    false_alarms = np.asarray(false_alarms, dtype=np.float64)
    misses = np.asarray(misses, dtype=np.float64)
    denominator = hits + false_alarms + misses
    return np.divide(
        hits,
        denominator,
        out=np.zeros_like(denominator, dtype=np.float64),
        where=denominator > 0,
    )

try:
    import lpips
except ImportError:
    lpips = None

try:
    from skimage.metrics import structural_similarity as cal_ssim
except ImportError:
    cal_ssim = None

_GLOBAL_LPIPS_SCORER = None


# =========================================================================
# 1. 基础工具函数
# =========================================================================

def _threshold(pred, true, threshold):
    """计算二值化的预测图和真实图，返回 (pred_map, true_map)。"""
    pred_map = np.greater_equal(pred, threshold).astype(np.float32)
    true_map = np.greater_equal(true, threshold).astype(np.float32)
    return pred_map, true_map


def _apply_spatial_tolerance(binary_map, pool_size):
    """
    """
    if pool_size <= 1:
        return binary_map

    shape_len = len(binary_map.shape)

    # Use reshape; numpy slices may be non-contiguous.
    if shape_len == 5:
        B, T, C, H, W = binary_map.shape
        x = torch.from_numpy(binary_map).reshape(B * T, C, H, W).float()
    elif shape_len == 4:
        B, T, H, W = binary_map.shape
        x = torch.from_numpy(binary_map).reshape(B * T, 1, H, W).float()
    elif shape_len == 3:
        B, H, W = binary_map.shape
        x = torch.from_numpy(binary_map).reshape(B, 1, H, W).float()
    else:
        x = torch.from_numpy(binary_map).unsqueeze(0).unsqueeze(0).float()

    pooled = torch.nn.functional.max_pool2d(x, kernel_size=pool_size, stride=pool_size)
    return pooled.numpy()


def calculate_confusion(pred, true, threshold):
    """核心混淆矩阵计算，返回 (TP/hits, FP/fas, FN/misses)。"""
    pred_map, true_map = _threshold(pred, true, threshold)
    hits = np.sum(pred_map * true_map, dtype=np.float64)  # TP: 预测有 & 真实有
    fas = np.sum(pred_map * (1 - true_map), dtype=np.float64)  # FP: 预测有 & 真实无
    misses = np.sum((1 - pred_map) * true_map, dtype=np.float64)  # FN: 预测无 & 真实有
    return hits, fas, misses


def POD(hits, misses, eps=1e-6): return hits / (hits + misses + eps)


def SUCR(hits, fas, eps=1e-6): return hits / (hits + fas + eps)


def CSI(hits, fas, misses, eps=1e-6): return hits / (hits + misses + fas + eps)


def HSS(hits, fas, misses, cn, eps=1e-6):
    num = 2 * (hits * cn - misses * fas)
    den = (hits + misses) * (misses + cn) + (hits + fas) * (fas + cn)
    return num / (den + eps)


def MAE(pred, true): return np.mean(np.abs(pred - true))


def MSE(pred, true): return np.mean((pred - true) ** 2)


def RMSE(pred, true): return np.sqrt(MSE(pred, true))


# =========================================================================
# 2. LPIPS 计算类
# =========================================================================
class LPIPS(nn.Module):
    def __init__(self, net='alex', use_gpu=True):
        super().__init__()
        self.use_gpu = use_gpu and torch.cuda.is_available()
        if lpips is None:
            raise ImportError('LPIPS requires the lpips package.')
        self.loss_fn = lpips.LPIPS(net=net)
        if self.use_gpu:
            self.loss_fn.cuda()

    def forward(self, pred, true):

        B, T, C, H, W = pred.shape
        pred = pred.reshape(-1, C, H, W)
        true = true.reshape(-1, C, H, W)

        pred_t = torch.from_numpy(pred).float()
        true_t = torch.from_numpy(true).float()

        if C == 1:
            pred_t = pred_t.repeat(1, 3, 1, 1)
            true_t = true_t.repeat(1, 3, 1, 1)

        max_val = max(1.0, pred_t.max().item(), true_t.max().item())
        pred_t = (pred_t / max_val) * 2 - 1
        true_t = (true_t / max_val) * 2 - 1

        mini_batch = 32
        scores = []
        N = pred_t.shape[0]

        with torch.no_grad():
            for i in range(0, N, mini_batch):
                p_batch = pred_t[i:i + mini_batch]
                t_batch = true_t[i:i + mini_batch]

                if self.use_gpu:
                    p_batch = p_batch.cuda()
                    t_batch = t_batch.cuda()

                batch_score = self.loss_fn(p_batch, t_batch).squeeze().cpu().numpy()
                if batch_score.ndim == 0:
                    scores.append(batch_score.item())
                else:
                    scores.extend(batch_score.tolist())

        scores_arr = np.array(scores).reshape(B, T)
        return np.mean(scores), np.mean(scores_arr, axis=0).tolist()


# =========================================================================
# 3. 主评估函数 (metric)
# =========================================================================

def metric(pred, true, mean=None, std=None, metrics=['mae', 'mse', 'radar_metrics'],
           clip_range=[0, 1], spatial_norm=False, return_log=True,
           dataset_name='default', channel_names=None, **kwargs):
    if mean is not None and std is not None:
        pred = pred * std + mean
        true = true * std + mean




    # ============================================================
    # Range diagnostics before any physical conversion or clipping
    # pred / true should normally be in [0, 1]
    # ============================================================
    pred = np.asarray(pred, dtype=np.float32)
    true = np.asarray(true, dtype=np.float32)
    pred_nonfinite = np.mean(~np.isfinite(pred))
    true_nonfinite = np.mean(~np.isfinite(true))
    if pred_nonfinite or true_nonfinite:
        raise ValueError(
            f'Non-finite radar values: prediction={pred_nonfinite:.2%}, target={true_nonfinite:.2%}.'
        )
    if 'lpips' in metrics and lpips is None:
        raise ImportError('LPIPS requires the lpips package.')
    if 'ssim' in metrics and cal_ssim is None:
        raise ImportError('SSIM requires the scikit-image package.')

    def _safe_sample_quantiles(
            array: np.ndarray,
            max_samples: int = 1_000_000,
    ):
        """Estimate quantiles without copying the entire test array."""
        flat = array.reshape(-1)

        step = max(1, flat.size // max_samples)
        sampled = flat[::step]
        sampled = sampled[np.isfinite(sampled)]

        if sampled.size == 0:
            return [float("nan")] * 5

        return np.quantile(
            sampled,
            [0.001, 0.01, 0.5, 0.99, 0.999],
        ).astype(float).tolist()

    pred_clipped_norm = np.clip(pred, 0.0, 1.0)

    range_diagnostics = {
        "pred_raw_min": float(np.nanmin(pred)),
        "pred_raw_max": float(np.nanmax(pred)),
        "true_raw_min": float(np.nanmin(true)),
        "true_raw_max": float(np.nanmax(true)),

        "pred_nonfinite_ratio": float(pred_nonfinite),
        "true_nonfinite_ratio": float(true_nonfinite),

        "pred_below_0_ratio": float(
            np.mean(pred < 0.0)
        ),
        "pred_above_1_ratio": float(
            np.mean(pred > 1.0)
        ),
        "pred_out_of_range_ratio": float(
            np.mean((pred < 0.0) | (pred > 1.0))
        ),

        "pred_clip_change_mae": float(
            np.mean(np.abs(pred - pred_clipped_norm))
        ),

        "pred_quantiles": _safe_sample_quantiles(pred),
        "true_quantiles": _safe_sample_quantiles(true),

        "pred_below_0_ratio_frame": np.mean(
            pred < 0.0,
            axis=(0, 2, 3, 4),
        ).astype(float).tolist(),

        "pred_above_1_ratio_frame": np.mean(
            pred > 1.0,
            axis=(0, 2, 3, 4),
        ).astype(float).tolist(),
    }

    print(
        "\n[Prediction Range Check] "
        f"min={range_diagnostics['pred_raw_min']:.6f} | "
        f"max={range_diagnostics['pred_raw_max']:.6f} | "
        f"below0={range_diagnostics['pred_below_0_ratio']:.6%} | "
        f"above1={range_diagnostics['pred_above_1_ratio']:.6%} | "
        f"out_of_range="
        f"{range_diagnostics['pred_out_of_range_ratio']:.6%} | "
        f"clip_change_mae="
        f"{range_diagnostics['pred_clip_change_mae']:.8f}"
    )














    METRIC_CONFIGS = {
        'cikm': {
            'scale': 95.0, 'offset': -10.0,
            'thresholds': [20, 30, 35, 40], 'use_pixel_threshold': False
        },
        'meteonet': {
            'scale': 70.0, 'offset': 0,
            'thresholds': [12, 18, 24, 32], 'use_pixel_threshold': False
        },
        'shanghai': {
            'scale': 90.0, 'offset': 0,
            'thresholds': [20, 30, 35, 40], 'use_pixel_threshold': False
        },
        'sevir': {
            'scale': 47.54, 'offset': 33.44,
            'thresholds': [16, 74, 133, 160, 181, 219], 'use_pixel_threshold': False
        },
        'default': {
            'scale': 1.0, 'offset': 0.0,
            'thresholds': [0.1, 0.25, 0.5], 'use_pixel_threshold': False
        }
    }

    cfg = METRIC_CONFIGS['default']
    for k in METRIC_CONFIGS.keys():
        if k in dataset_name.lower():
            cfg = METRIC_CONFIGS[k]
            break

    # Keep evaluation in the same physical value space as preprocessing.
    # Defaults remain unchanged for experiments without explicit overrides.
    cfg = dict(cfg)
    if kwargs.get('radar_value_scale') is not None:
        cfg['scale'] = float(kwargs['radar_value_scale'])
    if kwargs.get('radar_value_offset') is not None:
        cfg['offset'] = float(kwargs['radar_value_offset'])
    if kwargs.get('radar_metric_thresholds') is not None:
        cfg['thresholds'] = [float(v) for v in kwargs['radar_metric_thresholds']]

    pred_eval = pred * cfg['scale'] + cfg['offset']
    true_eval = true * cfg['scale'] + cfg['offset']

    if 'meteonet' in dataset_name.lower():
        max_val = 70.0
    elif 'shanghai' in dataset_name.lower():
        max_val = 90.0
    elif 'cikm' in dataset_name.lower():
        max_val = 85.0
    elif 'sevir' in dataset_name.lower():
        max_val = 255.0
    else:
        max_val = 1.0

    pred_eval = np.clip(pred_eval, 0, max_val)
    true_eval = np.clip(true_eval, 0, max_val)

    eval_res = dict(range_diagnostics)
    eval_log = ""
    target_pred = pred_eval
    target_true = true_eval

    B, T = target_pred.shape[:2]

    # Basic metrics.
    if 'mse' in metrics:
        eval_res['mse'] = MSE(target_pred, target_true)
        eval_res['mse_frame'] = [MSE(target_pred[:, i], target_true[:, i]) for i in range(T)]

    if 'mae' in metrics:
        eval_res['mae'] = MAE(target_pred, target_true)
        eval_res['mae_frame'] = [MAE(target_pred[:, i], target_true[:, i]) for i in range(T)]

    if 'rmse' in metrics:
        eval_res['rmse'] = RMSE(target_pred, target_true)
        eval_res['rmse_frame'] = [RMSE(target_pred[:, i], target_true[:, i]) for i in range(T)]

    # 2. 气象分类指标 (CSI, HSS, POD)
    if 'radar_metrics' in metrics or 'csi' in metrics:
        total_pixels = np.prod(pred.shape)
        avg_csi, avg_hss, avg_pod = [], [], []
        avg_csi_pool4, avg_csi_pool16 = [], []

        for t in cfg['thresholds']:
            current_t = t if not cfg['use_pixel_threshold'] else t / 255.0
            key_suffix = str(int(t)) if float(t).is_integer() else str(t).replace('.', 'p')

            hits, fas, misses = calculate_confusion(target_pred, target_true, current_t)
            cn = total_pixels - hits - misses - fas
            t_csi = CSI(hits, fas, misses)
            t_hss = HSS(hits, fas, misses, cn)
            t_pod = POD(hits, misses)

            # 总体 Pool 指标
            pred_map, true_map = _threshold(target_pred, target_true, current_t)

            pred_p4 = _apply_spatial_tolerance(pred_map, 4)
            true_p4 = _apply_spatial_tolerance(true_map, 4)
            t_csi_pool4 = CSI(np.sum(pred_p4 * true_p4, dtype=np.float64), np.sum(pred_p4 * (1 - true_p4), dtype=np.float64),
                              np.sum((1 - pred_p4) * true_p4, dtype=np.float64))

            pred_p16 = _apply_spatial_tolerance(pred_map, 16)
            true_p16 = _apply_spatial_tolerance(true_map, 16)
            t_csi_pool16 = CSI(np.sum(pred_p16 * true_p16, dtype=np.float64), np.sum(pred_p16 * (1 - true_p16), dtype=np.float64),
                               np.sum((1 - pred_p16) * true_p16, dtype=np.float64))

            eval_res[f'csi_{key_suffix}'] = t_csi
            eval_res[f'hss_{key_suffix}'] = t_hss
            eval_res[f'csi_pool4_{key_suffix}'] = t_csi_pool4
            eval_res[f'csi_pool16_{key_suffix}'] = t_csi_pool16

            # Per-step metrics.
            csi_frames, hss_frames, pool4_frames, pool16_frames = [], [], [], []

            # 计算单帧（跨 Batch）的总像素数，用于推导单帧的 cn (Correct Negatives)
            frame_pixels = np.prod(target_pred[:, 0].shape)

            for frame_idx in range(T):
                f_h, f_f, f_m = calculate_confusion(target_pred[:, frame_idx], target_true[:, frame_idx], current_t)

                csi_frames.append(CSI(f_h, f_f, f_m))

                f_cn = frame_pixels - f_h - f_f - f_m
                hss_frames.append(HSS(f_h, f_f, f_m, f_cn))

                # Pool-4 CSI
                pred_m_i, true_m_i = _threshold(
                    target_pred[:, frame_idx], target_true[:, frame_idx], current_t
                )
                pred_p4_i = _apply_spatial_tolerance(pred_m_i, 4)
                true_p4_i = _apply_spatial_tolerance(true_m_i, 4)
                pool4_frames.append(
                    CSI(
                        np.sum(pred_p4_i * true_p4_i, dtype=np.float64),
                        np.sum(pred_p4_i * (1 - true_p4_i), dtype=np.float64),
                        np.sum((1 - pred_p4_i) * true_p4_i, dtype=np.float64),
                    )
                )

                # Pool-16 CSI
                pred_p16_i = _apply_spatial_tolerance(pred_m_i, 16)
                true_p16_i = _apply_spatial_tolerance(true_m_i, 16)
                pool16_frames.append(
                    CSI(
                        np.sum(pred_p16_i * true_p16_i, dtype=np.float64),
                        np.sum(pred_p16_i * (1 - true_p16_i), dtype=np.float64),
                        np.sum((1 - pred_p16_i) * true_p16_i, dtype=np.float64),
                    )
                )

            eval_res[f'csi_{key_suffix}_frame'] = csi_frames
            eval_res[f'hss_{key_suffix}_frame'] = hss_frames
            eval_res[f'csi_pool4_{key_suffix}_frame'] = pool4_frames
            eval_res[f'csi_pool16_{key_suffix}_frame'] = pool16_frames

            avg_csi.append(t_csi);
            avg_hss.append(t_hss);
            avg_pod.append(t_pod)
            avg_csi_pool4.append(t_csi_pool4);
            avg_csi_pool16.append(t_csi_pool16)

        eval_res['avg_csi'] = np.mean(avg_csi)
        eval_res['avg_hss'] = np.mean(avg_hss)
        eval_res['pod'] = np.mean(avg_pod)
        eval_res['avg_csi_pool4'] = np.mean(avg_csi_pool4)
        eval_res['avg_csi_pool16'] = np.mean(avg_csi_pool16)

    # 3. 感知质量指标 (SSIM)
    if 'ssim' in metrics:
        ssim_sum = 0
        ssim_frames = np.zeros(T)
        for b in range(B):
            for t in range(T):
                val = cal_ssim(target_pred[b, t].squeeze(), target_true[b, t].squeeze(), data_range=max_val)
                ssim_sum += val
                ssim_frames[t] += val
        eval_res['ssim'] = ssim_sum / (B * T)
        eval_res['ssim_frame'] = (ssim_frames / B).tolist()

    global _GLOBAL_LPIPS_SCORER

    # 4. 感知误差 (LPIPS)
    if 'lpips' in metrics:
        if _GLOBAL_LPIPS_SCORER is None:
            _GLOBAL_LPIPS_SCORER = LPIPS(net='alex', use_gpu=True)
            _GLOBAL_LPIPS_SCORER.eval()
        overall_lpips, lpips_frames = _GLOBAL_LPIPS_SCORER(pred, true)
        if not np.isfinite(overall_lpips) or not np.isfinite(lpips_frames).all():
            raise ValueError('LPIPS returned non-finite scores.')
        eval_res['lpips'] = overall_lpips
        eval_res['lpips_frame'] = lpips_frames

    if return_log:
        for k, v in eval_res.items():
            if isinstance(v, list): continue
            val = f"{v:.4f}" if isinstance(v, (float, np.floating)) else str(v)
            eval_log += f"{k}:{val}, "

    return eval_res, eval_log



import os
import json
import numpy as np
from datetime import datetime

def save_eval_results(eval_res, eval_log, save_dir="./test_logs", exp_name="my_model", metadata=None):
    """
    将评估结果持久化保存到本地硬盘。
    - eval_res: 包含所有详细数据和逐帧数组的字典
    - eval_log: 终端打印的简略版字符串日志
    - save_dir: 保存的文件夹路径
    - exp_name: 实验名称
    """
    # Convert numpy values to JSON-serializable objects.
    def to_json_format(obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()  # 转换画图用的逐帧数组
        elif isinstance(obj, (np.float32, np.float64, np.float16)):
            return float(obj)    # 转换单独的指标数值
        elif isinstance(obj, (np.int32, np.int64)):
            return int(obj)
        elif isinstance(obj, np.generic):
            return obj.item()
        elif isinstance(obj, dict):
            return {k: to_json_format(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [to_json_format(i) for i in obj]
        return obj

    os.makedirs(save_dir, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    base_filename = f"{exp_name}_{timestamp}"

    txt_path = os.path.join(save_dir, f"{exp_name}_summary.txt")
    with open(txt_path, "a", encoding="utf-8") as f:
        f.write(f"[{timestamp}] {eval_log}\n")

    report = dict(eval_res)
    if metadata is not None:
        report['evaluation'] = metadata
    json_ready_res = to_json_format(report)

    json_path = os.path.join(save_dir, f"{base_filename}_full_data.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(json_ready_res, f, indent=4, sort_keys=True)

    print("\nEvaluation results saved.")
    print(f"  Summary: {txt_path}")
    print(f"  JSON: {json_path}")
