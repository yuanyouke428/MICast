
import json
import shutil
import logging
import os.path as osp
from lightning.pytorch.callbacks import Callback, ModelCheckpoint
from .main_utils import check_dir, collect_env, print_log, output_namespace


class SetupCallback(Callback):
    def __init__(self, prefix, setup_time, save_dir, ckpt_dir, args, method_info, argv_content=None):
        super().__init__()
        self.prefix = prefix
        self.setup_time = setup_time
        self.save_dir = save_dir
        self.ckpt_dir = ckpt_dir
        self.args = args
        self.config = args.__dict__
        self.argv_content = argv_content
        self.method_info = method_info

    def on_fit_start(self, trainer, pl_module):
        env_info_dict = collect_env()
        env_info = '\n'.join([(f'{k}: {v}') for k, v in env_info_dict.items()])
        dash_line = '-' * 60 + '\n'

        if trainer.global_rank == 0:
            # check dirs
            self.save_dir = check_dir(self.save_dir)
            self.ckpt_dir = check_dir(self.ckpt_dir)
            # setup log
            for handler in logging.root.handlers[:]:
                logging.root.removeHandler(handler)
            logging.basicConfig(level=logging.INFO,
                filename=osp.join(self.save_dir, '{}_{}.log'.format(self.prefix, self.setup_time)),
                filemode='a', format='%(asctime)s - %(message)s')
            # print env info
            print_log('Environment info:\n' + dash_line + env_info + '\n' + dash_line)
            sv_param = osp.join(self.save_dir, 'model_param.json')
            with open(sv_param, 'w') as file_obj:
                json.dump(self.config, file_obj)

            print_log(output_namespace(self.args))
            if self.method_info is not None:
                info, flops, fps, dash_line = self.method_info
                print_log('Model info:\n' + info+'\n' + flops+'\n' + fps + dash_line)


class EpochEndCallback(Callback):
    def on_train_epoch_end(self, trainer, pl_module, outputs=None):
        self.avg_train_loss = trainer.callback_metrics.get('train_loss')

    def on_validation_epoch_end(self, trainer, pl_module):
        lr = trainer.optimizers[0].param_groups[0]['lr']
        avg_val_loss = trainer.callback_metrics.get('val_loss')

        if hasattr(self, 'avg_train_loss'):
            print_log(f"Epoch {trainer.current_epoch}: Lr: {lr:.7f} | Train Loss: {self.avg_train_loss:.7f} | Vali Loss: {avg_val_loss:.7f}")

class BestCheckpointCallback(ModelCheckpoint):
    """Keep best.ckpt aligned with the checkpoint selected by this callback."""

    def _sync_best_checkpoint(self, trainer):
        if self.best_model_path and trainer.global_rank == 0:
            destination = osp.join(osp.dirname(self.best_model_path), 'best.ckpt')
            if osp.abspath(self.best_model_path) != osp.abspath(destination):
                shutil.copy(self.best_model_path, destination)

    def on_train_epoch_end(self, trainer, pl_module):
        super().on_train_epoch_end(trainer, pl_module)
        self._sync_best_checkpoint(trainer)

    def on_validation_end(self, trainer, pl_module):
        super().on_validation_end(trainer, pl_module)
        self._sync_best_checkpoint(trainer)

    def on_train_end(self, trainer, pl_module):
        super().on_train_end(trainer, pl_module)
        self._sync_best_checkpoint(trainer)

    def on_test_end(self, trainer, pl_module):
        super().on_test_end(trainer, pl_module)
        self._sync_best_checkpoint(trainer)


class PeriodicCheckpointCallback(Callback):
    """Save an additional resumable checkpoint at a fixed epoch interval."""

    def __init__(self, dirpath, every_n_epochs=10):
        super().__init__()
        self.dirpath = dirpath
        self.every_n_epochs = int(every_n_epochs)
        if self.every_n_epochs <= 0:
            raise ValueError("every_n_epochs must be a positive integer.")

    def on_validation_epoch_end(self, trainer, pl_module):
        epoch_number = trainer.current_epoch + 1
        if epoch_number % self.every_n_epochs != 0:
            return

        checkpoint_path = osp.join(
            self.dirpath,
            f"epoch-{epoch_number:03d}.ckpt",
        )
        # Lightning handles rank-zero writing and distributed synchronization.
        trainer.save_checkpoint(checkpoint_path)
        if trainer.global_rank == 0:
            print_log(f"Periodic checkpoint saved: {checkpoint_path}")
