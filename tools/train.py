# Copyright (c) CAIRI AI Lab. All rights reserved

import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from openstl.api import BaseExperiment
from openstl.utils import create_parser, load_config, merge_parser_config


def main():
    parser = create_parser()
    args = parser.parse_args()
    if not args.config_file or not Path(args.config_file).is_file():
        parser.error('Pass an existing configuration file with -c.')

    merge_parser_config(parser, args, load_config(args.config_file))
    experiment = BaseExperiment(args)
    experiment.train()
    if not getattr(args, 'skip_test_after_train', False):
        experiment.test()


if __name__ == '__main__':
    main()
