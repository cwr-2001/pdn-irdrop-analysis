"""JSON-driven argument parser for IR-Drop tasks.

Load a preset with ``python main.py --config configs/<name>.json`` (alias
``--arg_file``). All hyperparameters are defined in JSON files under
``configs/`` using the same schema as runtime ``arg.json``.
"""

import argparse
import json
import os
import sys

sys.path.append(os.getcwd())

CONFIG_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'configs')

CHOICE_KEYS = {
    'edge_model_type': [
        'EdgeRefineNet', 'EdgeRefineNetAttention', 'EdgeResidualRefiner'],
    'edge_lr_scheduler': ['cosine', 'constant'],
    'edge_loss_type': [
        'RefinementHybridLoss', 'ExplicitErrorLoss', 'IRDropLoss'],
    'f1_mode': ['top10', 'fixed'],
    'output_mode': ['residual', 'fusion', 'legacy'],
}


def load_config(path):
    with open(path, 'rt') as f:
        return json.load(f)


def resolve_config_path(task=None, arg_file=None):
    if arg_file and os.path.isfile(arg_file):
        return arg_file
    if task:
        candidate = os.path.join(CONFIG_DIR, f'{task}.json')
        if os.path.isfile(candidate):
            return candidate
    return None


def _parse_bool(value):
    if isinstance(value, bool):
        return value
    return str(value).lower() in ('true', '1', 'yes', 'on')


def _add_arg_from_value(parser, key, value):
    arg_name = f'--{key}'
    if key in CHOICE_KEYS:
        parser.add_argument(
            arg_name, default=value, choices=CHOICE_KEYS[key])
        return
    if isinstance(value, bool):
        parser.add_argument(arg_name, type=_parse_bool, default=value)
    elif isinstance(value, list):
        parser.add_argument(arg_name, default=value, nargs='+')
    elif isinstance(value, int) and not isinstance(value, bool):
        parser.add_argument(arg_name, default=value, type=int)
    elif isinstance(value, float):
        parser.add_argument(arg_name, default=value, type=float)
    elif value is None:
        parser.add_argument(arg_name, default=None)
    else:
        parser.add_argument(arg_name, default=value)


class Parser(object):
    def __init__(self) -> None:
        bootstrap = argparse.ArgumentParser(add_help=False)
        bootstrap.add_argument('--task', default='irdrop_mavi_tsde')
        bootstrap.add_argument(
            '--arg_file', '--config', default=None, dest='arg_file')
        boot_args, _ = bootstrap.parse_known_args()

        config_path = resolve_config_path(boot_args.task, boot_args.arg_file)
        defaults = {}
        if config_path and os.path.isfile(config_path):
            defaults = load_config(config_path)

        task = defaults.get('task', boot_args.task)
        if not defaults:
            raise FileNotFoundError(
                f'No JSON config found for task {task!r}. '
                f'Pass --config/--arg_file or add configs/{task}.json')

        self.parser = argparse.ArgumentParser(
            description='PDN IR-drop analysis (JSON config driven)')
        self.parser.add_argument('--task', default=task)
        self.parser.add_argument(
            '--arg_file', '--config', default=config_path, dest='arg_file',
            help='JSON config file (same schema as saved arg.json)')

        for key in sorted(defaults.keys()):
            if key in ('task', 'arg_file'):
                continue
            _add_arg_from_value(self.parser, key, defaults[key])
