import os
import os.path as osp

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset

from openstl.datasets.utils import create_loader


os.environ['HDF5_USE_FILE_LOCKING'] = 'FALSE'


class SEVIRDataset(Dataset):
    """Load grouped SEVIR VIL data from ``train/val/test/data``."""

    def __init__(self, data_root, data_name='sevir', mode='train', seq_len=25,
                 pre_seq_length=13, aft_seq_length=12, use_augment=False,
                 use_sevir_stats=True):
        super().__init__()
        self.data_root = data_root
        self.data_name = data_name
        self.mode = mode
        self.seq_len = seq_len
        self.pre_seq_length = pre_seq_length
        self.aft_seq_length = aft_seq_length
        self.use_augment = use_augment
        self.use_sevir_stats = use_sevir_stats

        self.sevir_mean = 33.44
        self.sevir_std = 47.54
        if use_sevir_stats:
            self.mean, self.std = self.sevir_mean, self.sevir_std
        else:
            self.mean, self.std = 0.0, 1.0

        self.file_name = f'{data_name}.h5'
        # Accept either a directory or the h5 file itself.
        if str(data_root).lower().endswith(('.h5', '.hdf5')):
            self.file_path = data_root
        else:
            self.file_path = osp.join(data_root, self.file_name)
        if not osp.exists(self.file_path):
            raise IOError(f'Dataset file not found: {self.file_path}')

        with h5py.File(self.file_path, 'r') as hf:
            if mode not in hf:
                raise KeyError(
                    f"Group '{mode}' not found in {self.file_path}. "
                    f'Available: {list(hf.keys())}')
            ds = hf[mode]['data']
            self.length = ds.shape[0]
            self.shape = ds.shape
            print(f'[{mode.upper()}] Dataset loaded. '
                  f'Length: {self.length}, Shape: {self.shape}')

    def __len__(self):
        return self.length

    def close(self):
        handle = getattr(self, 'hf', None)
        if handle is not None:
            handle.close()
            del self.hf
        if hasattr(self, 'data_ref'):
            del self.data_ref

    def __del__(self):
        self.close()

    @staticmethod
    def _augment_seq(x, y):
        if np.random.rand() > 0.5:
            x = torch.flip(x, dims=[-1])
            y = torch.flip(y, dims=[-1])
        return x, y

    def __getitem__(self, index):
        # Each worker lazily opens one persistent HDF5 handle.
        if not hasattr(self, 'hf'):
            self.hf = h5py.File(self.file_path, 'r')
            self.data_ref = self.hf[self.mode]['data']
        data = self.data_ref[index]

        if data.ndim == 3:
            data = data[..., np.newaxis]
        data = torch.as_tensor(data).permute(0, 3, 1, 2).float()

        x = data[:self.pre_seq_length]
        y = data[self.pre_seq_length:
                 self.pre_seq_length + self.aft_seq_length]
        if self.use_augment:
            x, y = self._augment_seq(x, y)

        if self.use_sevir_stats:
            x = (x - self.sevir_mean) / self.sevir_std
            y = (y - self.sevir_mean) / self.sevir_std
        else:
            x = x / 255.0
            y = y / 255.0
        return x, y


def load_data(batch_size, val_batch_size, data_root='./data/sevir/',
              num_workers=4, data_name='sevir', pre_seq_length=13,
              aft_seq_length=12, distributed=False, use_augment=False,
              use_prefetcher=False, drop_last=False, use_sevir_stats=True,
              **kwargs):
    common = dict(
        data_root=data_root,
        data_name=data_name,
        pre_seq_length=pre_seq_length,
        aft_seq_length=aft_seq_length,
        use_sevir_stats=use_sevir_stats,
    )
    train_set = SEVIRDataset(
        mode='train', use_augment=use_augment, **common)
    vali_set = SEVIRDataset(mode='val', use_augment=False, **common)
    test_set = SEVIRDataset(mode='test', use_augment=False, **common)

    train_loader = create_loader(
        train_set, batch_size=batch_size, shuffle=True, is_training=True,
        pin_memory=True, drop_last=True, num_workers=num_workers,
        distributed=distributed, use_prefetcher=use_prefetcher)
    val_loader = create_loader(
        vali_set, batch_size=val_batch_size, shuffle=False, is_training=False,
        pin_memory=True, drop_last=drop_last, num_workers=num_workers,
        distributed=distributed, use_prefetcher=use_prefetcher)
    test_loader = create_loader(
        test_set, batch_size=val_batch_size, shuffle=False, is_training=False,
        pin_memory=True, drop_last=drop_last, num_workers=num_workers,
        distributed=distributed, use_prefetcher=use_prefetcher)
    return train_loader, val_loader, test_loader
