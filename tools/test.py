# Copyright (c) CAIRI AI Lab. All rights reserved

import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from openstl.api import BaseExperiment
from openstl.core.metrics import save_eval_results
from openstl.utils import create_parser, get_dist_info, load_config, merge_parser_config


def main():
    parser = create_parser()
    args = parser.parse_args()
    if not args.config_file or not Path(args.config_file).is_file():
        parser.error('Pass an existing configuration file with -c.')

    merge_parser_config(parser, args, load_config(args.config_file))
    args.test = True
    experiment = BaseExperiment(args)
    results = experiment.test()
    if get_dist_info()[0] == 0:
        name = f'{args.dataname}_{args.method}'
        save_eval_results(
            eval_res=results,
            eval_log=f'{name} evaluation',
            save_dir=Path(args.res_dir) / 'test_json_logs',
            exp_name=name,
            metadata=experiment.test_metadata,
        )


if __name__ == '__main__':
    main()
