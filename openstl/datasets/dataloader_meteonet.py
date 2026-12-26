import h5py
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset
from openstl.datasets.utils import create_loader


class MeteoNetDataset(Dataset):
    """MeteoNet sequences stored under the HDF5 train, val and test groups."""

    def __init__(self, data_root, mode='train', pre_seq_length=5, aft_seq_length=20, use_augment=False):
        super().__init__()
        self.data_root = data_root
        self.pre_seq_length = pre_seq_length
        self.aft_seq_length = aft_seq_length
        self.use_augment = use_augment  # OpenSTL 标准接口保留

        # DiffCast 参数
        self.pixel_scale = 70.0  # 原始数据归一化因子
        self.target_size = (128, 128)

        # OpenSTL BaseDataModule 必须要求的属性
        # 因为我们只是做了简单的除法归一化 (x / 70)，没有做减均值除方差
        # 所以这里 mean 设为 0，std 设为 1，表示不需要额外反归一化
        self.mean = 0.0
        self.std = 1.0
        self.data_name = 'meteonet'

        if mode not in ('train', 'val', 'test'):
            raise ValueError(f"Unsupported MeteoNet split: {mode!r}")
        self.type = mode

        # 获取数据集长度
        # 注意：为了避免多进程读取冲突，这里只读取长度，不保持文件句柄
        with h5py.File(self.data_root, 'r') as f:
            group = f.get(self.type)
            if not isinstance(group, h5py.Group):
                raise ValueError(f"MeteoNet split {self.type!r} is missing or not a group in {self.data_root}")
            self.keys = sorted(
                (key for key in group if key.isdigit()), key=int
            )
            self.all_len = len(self.keys)
            if self.all_len <= 0:
                raise ValueError(f"MeteoNet split {self.type!r} is empty in {self.data_root}")
        print(f"MeteoNet [{mode}] Loaded {self.all_len} samples.")

    def __len__(self):
        return self.all_len

    def __getitem__(self, index):
        # 在 getitem 中打开文件以支持多线程 (num_workers > 0)
        with h5py.File(self.data_root, 'r') as f:
            # 读取原始数据 (25, 565, 784)
            # 每个分组独立建立索引，支持划分后未重新编号的样本。
            key = self.keys[index]
            imgs = f[self.type][key][()]

        required_length = self.pre_seq_length + self.aft_seq_length
        if imgs.shape[0] < required_length:
            raise ValueError(
                f"MeteoNet {self.type}/{key} has {imgs.shape[0]} frames, "
                f"need {required_length}"
            )

        # 1. 转为 Tensor 并归一化
        frames = torch.from_numpy(imgs).float()
        frames = frames / self.pixel_scale

        # 2. 调整维度 (T, H, W) -> (T, C, H, W) 或 (T, 1, H, W)
        if frames.ndim == 3:
            frames = frames.unsqueeze(1)

        # 3. 缩放 (Resize) 到 128x128
        # interpolate 需要输入 (N, C, H, W)，这里 T 维度充当 N
        frames = F.interpolate(frames, size=self.target_size, mode='bilinear', align_corners=False)

        # 4. 切分输入和输出
        data = frames[:self.pre_seq_length]
        labels = frames[self.pre_seq_length: self.pre_seq_length + self.aft_seq_length]

        return data, labels


def load_data(batch_size, val_batch_size, data_root, num_workers=4,
              pre_seq_length=5, aft_seq_length=20, distributed=False, **kwargs):
    # 训练集
    train_set = MeteoNetDataset(data_root, mode='train',
                                pre_seq_length=pre_seq_length, aft_seq_length=aft_seq_length)
    # 验证集
    val_set = MeteoNetDataset(data_root, mode='val',
                              pre_seq_length=pre_seq_length, aft_seq_length=aft_seq_length)
    # 测试集
    test_set = MeteoNetDataset(data_root, mode='test',
                               pre_seq_length=pre_seq_length, aft_seq_length=aft_seq_length)

    dataloader_train = create_loader(train_set, batch_size=batch_size, shuffle=True,
                                     is_training=True, pin_memory=True, num_workers=num_workers,
                                     distributed=distributed)

    dataloader_val = create_loader(val_set, batch_size=val_batch_size, shuffle=False,
                                   is_training=False, pin_memory=True, num_workers=num_workers,
                                   distributed=distributed)

    dataloader_test = create_loader(test_set, batch_size=val_batch_size, shuffle=False,
                                    is_training=False, pin_memory=True, num_workers=num_workers,
                                    distributed=distributed)

    return dataloader_train, dataloader_val, dataloader_test
