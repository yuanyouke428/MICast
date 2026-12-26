# Copyright (c) CAIRI AI Lab. All rights reserved

import sys
import time
import warnings
import os.path as osp

import torch

from openstl.methods import method_maps
from openstl.datasets import BaseDataModule
from openstl.utils import (get_dataset, SetupCallback,
                           EpochEndCallback, BestCheckpointCallback,
                           PeriodicCheckpointCallback)

from lightning import seed_everything, Trainer
import lightning.pytorch.callbacks as lc




class BaseExperiment(object):
    """The basic class of PyTorch training and evaluation."""

    def __init__(self, args, dataloaders=None, strategy='auto'):
        """Initialize experiments (non-dist as an example)"""
        self.args = args
        self.config = self.args.__dict__
        self.method = None
        method_class = method_maps[args.method.casefold()]
        self.args.method = 'MICast'
        self._dist = self.args.dist

        base_dir = args.res_dir if args.res_dir is not None else 'work_dirs'
        save_dir = osp.join(base_dir, args.ex_name if not args.ex_name.startswith(args.res_dir) \
            else args.ex_name.split(args.res_dir + '/')[-1])
        ckpt_dir = osp.join(save_dir, 'checkpoints')

        seed_everything(args.seed)
        self.data = self._get_data(dataloaders)
        self.method = method_class(
            steps_per_epoch=len(self.data.train_loader),
            test_mean=self.data.test_mean,
            test_std=self.data.test_std,
            save_dir=save_dir,
            **self.config,
        )
        callbacks, self.save_dir = self._load_callbacks(args, save_dir, ckpt_dir)
        self.trainer = self._init_trainer(self.args, callbacks, strategy)

    def _init_trainer(self, args, callbacks, strategy):
        use_cpu = getattr(args, 'device', 'cuda') == 'cpu'
        return Trainer(
            devices=1 if use_cpu else args.gpus,
            max_epochs=args.epoch,
            strategy=strategy,
            accelerator='cpu' if use_cpu else 'gpu',
            callbacks=callbacks,
        )

    def _load_callbacks(self, args, save_dir, ckpt_dir):
        method_info = None

        setup_callback = SetupCallback(
            prefix='train' if (not args.test) else 'test',
            setup_time=time.strftime('%Y%m%d_%H%M%S', time.localtime()),
            save_dir=save_dir,
            ckpt_dir=ckpt_dir,
            args=args,
            method_info=method_info,
            argv_content=sys.argv + ["gpus: {}".format(torch.cuda.device_count())],
        )

        configured_metrics = getattr(args, 'metrics', None) or []
        default_checkpoint_metric = (
            'val_avg_csi'
            if 'radar_metrics' in configured_metrics
            else 'val_loss'
        )
        checkpoint_metric = (
            getattr(args, 'metric_for_bestckpt', None)
            or default_checkpoint_metric
        )
        checkpoint_mode = getattr(args, 'metric_mode', None)
        if checkpoint_mode is None:
            maximize_tokens = ('csi', 'hss', 'ssim', 'psnr', 'pod', 'accuracy')
            checkpoint_mode = 'max' if any(
                token in checkpoint_metric.lower() for token in maximize_tokens
            ) else 'min'
        if checkpoint_mode not in ('min', 'max'):
            raise ValueError(
                f"metric_mode must be 'min' or 'max', got {checkpoint_mode!r}."
            )

        ckpt_callback = BestCheckpointCallback(
            monitor=checkpoint_metric,
            filename='best-{epoch:03d}',
            mode=checkpoint_mode,
            save_last=True,
            dirpath=ckpt_dir,
            verbose=True,
            every_n_epochs=args.log_step,
        )

        epochend_callback = EpochEndCallback()

        callbacks = [setup_callback, ckpt_callback, epochend_callback]

        save_every_n_epochs = int(
            getattr(args, 'save_every_n_epochs', 0) or 0
        )
        if save_every_n_epochs > 0:
            callbacks.append(
                PeriodicCheckpointCallback(
                    dirpath=ckpt_dir,
                    every_n_epochs=save_every_n_epochs,
                )
            )

        if args.patience is not None and args.patience > 0:
            early_stop_callback = lc.EarlyStopping(
                monitor=checkpoint_metric,
                patience=args.patience,
                mode=checkpoint_mode,
                verbose=True,
            )
            callbacks.append(early_stop_callback)

        if args.sched:
            callbacks.append(lc.LearningRateMonitor(logging_interval=None))
        return callbacks, save_dir

    def _get_data(self, dataloaders=None):
        """Prepare datasets and dataloaders"""
        if dataloaders is None:
            train_loader, vali_loader, test_loader = \
                get_dataset(self.args.dataname, self.config)
        else:
            train_loader, vali_loader, test_loader = dataloaders

        if any(loader is None for loader in (train_loader, vali_loader, test_loader)):
            raise ValueError('Separate training, validation, and test loaders are required.')
        datasets = (train_loader.dataset, vali_loader.dataset, test_loader.dataset)
        if len({id(dataset) for dataset in datasets}) != len(datasets):
            raise ValueError('Training, validation, and test loaders share a dataset.')
        return BaseDataModule(train_loader, vali_loader, test_loader)

    def train(self):
        self.trainer.fit(self.method, self.data, ckpt_path=self.args.ckpt_path if self.args.ckpt_path else None)

    def _test_settings(self):
        hparams = self.method.hparams
        model = self.method.model
        motion = model.motion_head
        memory = model.evolution_memory
        settings = {
            key: hparams.get(key)
            for key in ('dataname', 'in_shape', 'pre_seq_length', 'aft_seq_length',
                        'use_sevir_stats', 'test_mean', 'test_std', 'drop_last')
        }
        settings.update({
            'trajectory_integration_steps': model.trajectory_integration_steps,
            'max_velocity_per_step': motion.max_velocity_per_step,
            'max_trend_change': motion.max_trend_change,
            'max_local_velocity': motion.max_local_velocity,
            'max_local_trend': motion.max_local_trend,
            'local_smoothing_kernel': motion.local_smoothing_kernel,
            'enable_local_motion': motion.enable_local_motion,
            'enable_motion_trend': motion.enable_motion_trend,
            'enable_adaptive_trend_gate': motion.enable_adaptive_trend_gate,
            'enable_evolution_memory': memory is not None,
            'radar_value_scale': self.method.radar_value_scale,
            'radar_value_offset': self.method.radar_value_offset,
            'radar_metric_thresholds': self.method.radar_metric_thresholds,
        })
        if memory is not None:
            settings.update({
                'num_memory_trajectories': memory.num_trajectories,
                'max_intensity_correction': memory.max_intensity_correction,
                'memory_temperature': memory.memory_temperature,
            })
        return settings

    def test(self):
        checkpoint_path = self.args.ckpt_path or osp.join(
            self.save_dir, 'checkpoints', 'best.ckpt'
        )
        if not osp.isfile(checkpoint_path):
            raise FileNotFoundError(f'Checkpoint not found: {checkpoint_path}')

        checkpoint = torch.load(checkpoint_path, map_location='cpu')
        saved_args = checkpoint.get('hyper_parameters') or {}
        settings = self._test_settings()
        if not saved_args:
            warnings.warn('Checkpoint has no saved configuration to compare.', stacklevel=2)
        for key, expected in settings.items():
            if expected is None or key not in saved_args:
                continue
            saved = saved_args[key]
            if key in ('in_shape', 'radar_metric_thresholds'):
                saved, expected = tuple(saved), tuple(expected)
            if saved != expected:
                raise ValueError(
                    f'Checkpoint uses {key}={saved!r} but the config specifies {expected!r}.'
                )

        self.method.load_state_dict(checkpoint.get('state_dict', checkpoint))
        self.trainer.test(self.method, self.data)
        results = getattr(self.method, 'eval_res_to_save', None)
        if not results:
            raise RuntimeError('Testing produced no metrics. Check the test dataset and batch settings.')

        data_root = getattr(self.args, 'data_root', None)
        self.test_metadata = {
            'checkpoint_path': osp.abspath(checkpoint_path),
            'data_root': osp.abspath(data_root) if data_root is not None else None,
            'metrics': self.method.metric_list,
            'settings': settings,
        }
        return results
