# Copyright (c) CAIRI AI Lab. All rights reserved

import cv2
import os
import logging
import subprocess
import sys
from collections import defaultdict, OrderedDict
from typing import Tuple

import torch
import torchvision
from torch import distributed as dist

import openstl
from .config_utils import Config


def _version_lines(command):
    try:
        output = subprocess.check_output(
            command, stderr=subprocess.STDOUT, text=True, errors='replace', timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return ['Not available']
    return output.strip().splitlines() or ['Not available']


def collect_env():
    """Collect the information of the running environments."""
    env_info = {}
    env_info['sys.platform'] = sys.platform
    env_info['Python'] = sys.version.replace('\n', '')

    cuda_available = torch.cuda.is_available()
    env_info['CUDA available'] = cuda_available

    if cuda_available:
        from torch.utils.cpp_extension import CUDA_HOME
        env_info['CUDA_HOME'] = CUDA_HOME

        if CUDA_HOME is not None and os.path.isdir(CUDA_HOME):
            nvcc = os.path.join(CUDA_HOME, 'bin', 'nvcc')
            env_info['NVCC'] = _version_lines([nvcc, '-V'])[-1]

        devices = defaultdict(list)
        for k in range(torch.cuda.device_count()):
            devices[torch.cuda.get_device_name(k)].append(str(k))
        for name, devids in devices.items():
            env_info['GPU ' + ','.join(devids)] = name

    env_info['GCC'] = _version_lines(['gcc', '--version'])[0]

    env_info['PyTorch'] = torch.__version__
    env_info['PyTorch compiling details'] = torch.__config__.show()
    env_info['TorchVision'] = torchvision.__version__
    env_info['OpenCV'] = cv2.__version__

    env_info['openstl'] = openstl.__version__

    return env_info


def print_log(message):
    print(message)
    logging.info(message)


def output_namespace(namespace):
    configs = namespace.__dict__
    message = ''
    for k, v in configs.items():
        message += '\n' + k + ': \t' + str(v) + '\t'
    return message


def check_dir(path):
    if not os.path.exists(path):
        os.makedirs(path)
        return path
    return path


def get_dataset(dataname, config):
    from openstl.datasets import dataset_parameters
    from openstl.datasets import load_data
    for key, value in dataset_parameters[dataname].items():
        config.setdefault(key, value)
    return load_data(**config)


def measure_throughput(model, input_dummy):

    def get_batch_size(H, W):
        max_side = max(H, W)
        if max_side >= 128:
            bs = 10
            repetitions = 1000
        else:
            bs = 100
            repetitions = 100
        return bs, repetitions

    if isinstance(input_dummy, tuple):
        input_dummy = list(input_dummy)
        _, T, C, H, W = input_dummy[0].shape
        bs, repetitions = get_batch_size(H, W)
        _input = torch.rand(bs, T, C, H, W).to(input_dummy[0].device)
        input_dummy[0] = _input
        input_dummy = tuple(input_dummy)
    else:
        _, T, C, H, W = input_dummy.shape
        bs, repetitions = get_batch_size(H, W)
        input_dummy = torch.rand(bs, T, C, H, W).to(input_dummy.device)
    total_time = 0
    with torch.no_grad():
        for _ in range(repetitions):
            starter, ender = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            starter.record()
            if isinstance(input_dummy, tuple):
                _ = model(*input_dummy)
            else:
                _ = model(input_dummy)
            ender.record()
            torch.cuda.synchronize()
            curr_time = starter.elapsed_time(ender) / 1000
            total_time += curr_time
    Throughput = (repetitions * bs) / total_time
    return Throughput


def load_config(filename: str):
    print(f'Loading config from {filename}')
    return Config.fromfile(filename)._cfg_dict


def update_config(args, config, exclude_keys=list()):
    """update the args dict with a new config"""
    assert isinstance(args, dict) and isinstance(config, dict)
    for k in config.keys():
        if args.get(k, False):
            if args[k] != config[k] and k not in exclude_keys and args[k] is not None:
                print(f'overwrite config key -- {k}: {config[k]} -> {args[k]}')
            else:
                args[k] = config[k]
        else:
            args[k] = config[k]
    return args


def merge_parser_config(parser, parsed_args, file_config, argv=None):
    """Merge defaults, a config file and only explicitly supplied CLI values.

    Argparse defaults cannot be distinguished by :func:`update_config` from
    values typed by the user.  Defaults such as ``batch_size=16`` therefore
    used to overwrite memory-safe model configs.  Here file values replace
    parser defaults, while explicit command-line options replace file values.
    """
    import sys

    if argv is None:
        argv = sys.argv[1:]
    option_to_dest = {
        option: action.dest
        for action in parser._actions
        for option in action.option_strings
    }
    explicit_destinations = {
        option_to_dest[token.split('=', 1)[0]]
        for token in argv
        if token.split('=', 1)[0] in option_to_dest
    }

    merged = vars(parser.parse_args([]))
    merged.update(dict(file_config))
    parsed_values = vars(parsed_args)
    for destination in explicit_destinations:
        merged[destination] = parsed_values[destination]

    # Preserve the legacy meaning of --overwrite for callers that explicitly
    # request every parser value, including defaults, to win.
    if parsed_values.get('overwrite', False):
        merged.update(parsed_values)

    parsed_args.__dict__.clear()
    parsed_args.__dict__.update(merged)
    return parsed_args.__dict__


def weights_to_cpu(state_dict: OrderedDict) -> OrderedDict:
    """Copy a model state_dict to cpu.

    Args:
        state_dict (OrderedDict): Model weights on GPU.

    Returns:
        OrderedDict: Model weights on GPU.
    """
    state_dict_cpu = OrderedDict()
    for key, val in state_dict.items():
        state_dict_cpu[key] = val.cpu()
    # Keep metadata in state_dict
    state_dict_cpu._metadata = getattr(  # type: ignore
        state_dict, '_metadata', OrderedDict())
    return state_dict_cpu


def get_dist_info() -> Tuple[int, int]:
    if dist.is_available() and dist.is_initialized():
        rank = dist.get_rank()
        world_size = dist.get_world_size()
    else:
        rank = 0
        world_size = 1
    return rank, world_size
