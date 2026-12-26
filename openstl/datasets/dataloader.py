# Copyright (c) CAIRI AI Lab. All rights reserved

from pathlib import Path

import h5py


def _check_split_groups(path, validation_name, *, stacked=False):
    names = ('train', validation_name, 'test')
    with h5py.File(path, 'r') as dataset:
        groups = [dataset.get(name) for name in names]
        if any(not isinstance(group, h5py.Group) for group in groups):
            missing = [name for name, group in zip(names, groups)
                       if not isinstance(group, h5py.Group)]
            raise ValueError(f'{path} is missing HDF5 split groups: {", ".join(missing)}.')
        split_objects = [group['data'] for group in groups] if stacked else groups
        for first, group in enumerate(groups):
            for second in range(first):
                if group.id == groups[second].id or split_objects[first].id == split_objects[second].id:
                    raise ValueError(
                        f'{path}: the {names[first]} and {names[second]} splits refer '
                        'to the same HDF5 object.'
                    )


def load_data(dataname, batch_size, val_batch_size, num_workers, data_root, dist=False, **kwargs):
    data_path = Path(data_root)
    cfg_dataloader = dict(
        pre_seq_length=kwargs.get('pre_seq_length', 10),
        aft_seq_length=kwargs.get('aft_seq_length', 10),
        in_shape=kwargs.get('in_shape'),
        distributed=dist,
        use_augment=kwargs.get('use_augment', False),
        use_prefetcher=kwargs.get('use_prefetcher', False),
        drop_last=kwargs.get('drop_last', False),
    )

    if dataname == 'sevir':
        from .dataloader_sevir import load_data

        data_name = kwargs.get('data_name', 'sevir')
        if data_path.suffix.lower() not in ('.h5', '.hdf5'):
            data_path /= f'{data_name}.h5'
        cfg_dataloader['data_name'] = data_name
        cfg_dataloader['use_sevir_stats'] = kwargs.get('use_sevir_stats', True)
    elif dataname == 'meteonet':
        from .dataloader_meteonet import load_data
    elif dataname == 'shanghai':
        from .dataloader_shanghai import load_data

        if data_path.is_dir():
            data_path /= 'shanghai.h5'
    elif dataname == 'cikm':
        from .dataloader_cikm import load_data
    else:
        raise ValueError(f'Unsupported dataset: {dataname}')

    validation_name = 'valid' if dataname == 'cikm' else 'val'
    _check_split_groups(data_path, validation_name, stacked=dataname == 'sevir')
    return load_data(batch_size, val_batch_size, str(data_path), num_workers, **cfg_dataloader)
