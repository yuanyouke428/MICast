import os
import h5py
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset
from openstl.datasets.utils import create_loader


class ShanghaiDataset(Dataset):
    """
    Shanghai Radar Dataset
    解决 Key 不连续和非 "0","1"..."N" 命名的问题
    """

    def __init__(self, data_root, mode='train', pre_seq_length=5, aft_seq_length=20,
                 use_augment=False, target_size=128):
        super().__init__()
        self.pre_seq_length = pre_seq_length
        self.aft_seq_length = aft_seq_length
        self.use_augment = use_augment
        self.target_size = (target_size, target_size) if isinstance(target_size, int) else target_size

        self.mean = 0.0
        self.std = 1.0
        self.data_name = 'shanghai'

        if os.path.isdir(data_root):
            self.file_path = os.path.join(data_root, 'shanghai.h5')
        else:
            self.file_path = data_root

        if not os.path.exists(self.file_path):
            raise FileNotFoundError(f"Shanghai dataset file not found at: {self.file_path}")

        if mode not in ('train', 'val', 'test'):
            raise ValueError(f"Unsupported Shanghai split: {mode!r}")
        self.group_name = mode

        with h5py.File(self.file_path, 'r') as f:
            group = f.get(self.group_name)
            if not isinstance(group, h5py.Group):
                raise ValueError(f"Shanghai split {self.group_name!r} is missing or not a group in {self.file_path}")

            all_keys = list(group)

            # 过滤掉非样本 Key (比如有些 h5 会存 'length', 'config' 等)
            # 假设样本 Key 都是数字组成的字符串
            self.keys = [k for k in all_keys if k.isdigit()]

            self.keys.sort(key=lambda x: int(x))

            if len(self.keys) == 0:
                raise ValueError(f"No valid sample keys found in group {self.group_name}")

            print(f"[{mode}] Loaded {len(self.keys)} samples. First key: {self.keys[0]}, Last key: {self.keys[-1]}")

    def __len__(self):
        return len(self.keys)

    def __getitem__(self, index):
        key = self.keys[index]

        with h5py.File(self.file_path, 'r') as f:
            data = f[self.group_name][key][()]

        data = data[:, np.newaxis, :, :]

        # Divide raw values by 255 to normalize.
        data = torch.from_numpy(data).float() / 255.0

        # Resize (501 -> 128)
        if self.target_size is not None:
            H, W = data.shape[-2], data.shape[-1]
            if (H, W) != self.target_size:
                data = F.interpolate(data, size=self.target_size, mode='bilinear', align_corners=False)

        total_req = self.pre_seq_length + self.aft_seq_length
        if data.shape[0] < total_req:
            raise ValueError(f"Sample {key} has {data.shape[0]} frames, need {total_req}")

        input_data = data[:self.pre_seq_length]
        output_data = data[self.pre_seq_length: total_req]

        return input_data, output_data


def load_data(batch_size, val_batch_size, data_root, num_workers=4,
              pre_seq_length=5, aft_seq_length=20, in_shape=None,
              distributed=False, **kwargs):
    target_size = in_shape[-1] if (in_shape and len(in_shape) == 4) else 128

    train_set = ShanghaiDataset(data_root, mode='train',
                                pre_seq_length=pre_seq_length, aft_seq_length=aft_seq_length,
                                target_size=target_size)
    val_set = ShanghaiDataset(data_root, mode='val',
                              pre_seq_length=pre_seq_length, aft_seq_length=aft_seq_length,
                              target_size=target_size)
    test_set = ShanghaiDataset(data_root, mode='test',
                               pre_seq_length=pre_seq_length, aft_seq_length=aft_seq_length,
                               target_size=target_size)

    dataloader_train = create_loader(train_set, batch_size=batch_size, shuffle=True,
                                     is_training=True, pin_memory=True, num_workers=num_workers,
                                     distributed=distributed)
    dataloader_val = create_loader(val_set, batch_size=val_batch_size, shuffle=False,
                                   is_training=False, pin_memory=True, num_workers=num_workers, distributed=distributed)
    dataloader_test = create_loader(test_set, batch_size=val_batch_size, shuffle=False,
                                    is_training=False, pin_memory=True, num_workers=num_workers,
                                    distributed=distributed)

    return dataloader_train, dataloader_val, dataloader_test
