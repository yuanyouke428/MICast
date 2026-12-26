"""MI-Cast on the 128 x 128 CIKM grid."""

method = 'MICast'
model = 'MICast'

# Formal CIKM run: center-pad 101x101 frames to the baselines' 128x128 grid.
dataname = 'cikm'
data_name = 'cikm'
data_root = './data/cikm.h5'
pre_seq_length = 5
aft_seq_length = 10
total_length = 15
in_shape = [5, 1, 128, 128]

motion_dim = 32
max_velocity_per_step = 2.0
max_trend_change = 0.5
max_local_velocity = 0.5
max_local_trend = 0.15
trajectory_integration_steps = 4
local_smoothing_kernel = 3
enable_motion_trend = True
enable_local_motion = True
enable_adaptive_trend_gate = False

enable_evolution_memory = True
evolution_dim = 32
memory_dim = 32
num_memory_trajectories = 8
memory_temperature = 0.25
max_intensity_correction = 0.25
initial_amplitude_bias = -3.0

# Main objective: future LNCC + 0.1 * history LNCC + unclipped-forecast WMSE.
# Weight-normalized reconstruction:
#   sum((1 + 2*y**2) * (prediction-y)**2) / sum(1 + 2*y**2).
loss_mode = 'intensity_weighted_joint_mse'
lambda_reconstruction = 1.0
intensity_weight_alpha = 2.0
intensity_weight_power = 2.0
lncc_scales = [1, 2, 4]
lncc_window_size = 9
motion_rain_threshold = 0.01
lncc_eps = 1e-5
lambda_history_motion = 0.1

# Retain the current CIKM baselines' evaluation mapping and thresholds.
radar_value_scale = 95.0
radar_value_offset = -10.0
radar_metric_thresholds = [20, 30, 35, 40]
metric_for_bestckpt = 'val_avg_csi'
metric_mode = 'max'
lead_time_metric_ranges = [
    ['t1_5', 1, 5],
    ['t6_10', 6, 10],
]

# Match the MeteoNet WMSE main run: at most 100 epochs and patience 15.
opt = 'adam'
lr = 3e-4
weight_decay = 0.0
batch_size = 4
val_batch_size = 8
num_workers = 4
sched = 'onecycle'
warmup_epoch = 0
warmup_lr = 1e-5
min_lr = 1e-6
final_div_factor = 10000.0
epoch = 100
patience = 15
clip_grad = 1.0
clip_mode = 'norm'
drop = 0.0
drop_path = 0.0
drop_last = False
mean = [0.0]
std = [1.0]
debug_log_interval = 1
metrics = ['mse', 'mae', 'pod', 'ssim', 'lpips', 'radar_metrics']
seed = 42
# Run tools/test.py separately with an explicitly selected checkpoint.
skip_test_after_train = True
