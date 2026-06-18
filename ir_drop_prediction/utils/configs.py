# Copyright 2022 CircuitNet. All rights reserved.
"""Argument parser for IR-Drop tasks (irdrop_mavi*).

Task names select dataset defaults, model type, and loss settings. Use with
``main.py --arg_file`` to load a JSON preset, or pass ``--task`` on CLI.
"""

import argparse
import json
import os
import sys

sys.path.append(os.getcwd())


class Parser(object):
    def __init__(self) -> None:
        self.parser = argparse.ArgumentParser()
        self.parser.add_argument('--task', default='irdrop_mavi')

        self.parser.add_argument('--save_path', default='work_dir/irdrop/')
    
        self.parser.add_argument('--pretrained', default=None)

        self.parser.add_argument('--max_iters', default=200000)
        self.parser.add_argument('--max_epochs', default=200, type=int)
        self.parser.add_argument('--checkpoint_epoch_freq', default=3, type=int,
                                 help='Save checkpoint every N epochs')
        self.parser.add_argument('--eval_epoch_freq', default=5, type=int,
                                 help='Run test eval every N epochs')
        self.parser.add_argument('--test_only', action='store_true')
        self.parser.add_argument('--arg_file', default=None)
        self.parser.add_argument('--cpu', action='store_true')
        self.get_remainder()

    def _task_name(self):
        """Resolve task from CLI or --arg_file before registering task-specific flags."""
        args, _ = self.parser.parse_known_args()
        if args.task != self.parser.get_default('task'):
            return args.task
        if args.arg_file and os.path.isfile(args.arg_file):
            try:
                with open(args.arg_file, 'rt') as f:
                    cfg = json.load(f)
                if cfg.get('task'):
                    return cfg['task']
            except (json.JSONDecodeError, OSError):
                pass
        return args.task
    def _add_irdrop_common_args(self):
        """Shared dataset / loss flags for all irdrop_mavi* tasks."""
        self.parser.add_argument('--dataroot', default='./data/IR_drop',
                                 help='Root dir of feature/label .npy pairs (see files/*.csv)')
        self.parser.add_argument('--ann_file_train', default='./files/train_N28.csv')
        self.parser.add_argument('--ann_file_test', default='./files/test_N28.csv')
        self.parser.add_argument('--dataset_type', default='IRDropDataset')
        self.parser.add_argument('--batch_size', default=16, type=int)
        self.parser.add_argument('--test_batch_size', default=None, type=int,
                                 help='Test/eval batch size (default: batch_size).')
        self.parser.add_argument('--test_num_workers', default=4, type=int,
                                 help='DataLoader workers for test/eval.')
        self.parser.add_argument('--aug_pipeline', default=['Flip'], nargs='+')
        self.parser.add_argument('--feature_channels', default=None, nargs='+', type=int,
                                 help='Optional feature channel indices after HWC→CHW '
                                      '(e.g. 1-24 = power_i/s/sca/all + power_t, skip M1).')
        self.parser.add_argument('--in_channels', default=1, type=int)
        self.parser.add_argument('--out_channels', default=4, type=int)
        self.parser.add_argument('--lr', default=2e-4, type=float)
        self.parser.add_argument('--weight_decay', default=1e-2, type=float)
        self.parser.add_argument('--loss_type', default='IRDropHybridLoss')
        self.parser.add_argument('--loss_weight', default=100.0, type=float)
        self.parser.add_argument('--hotspot_alpha', default=0.5, type=float)
        self.parser.add_argument('--hotspot_gamma', default=1.0, type=float)
        self.parser.add_argument('--edge_weight', default=0.05, type=float)
        self.parser.add_argument('--hotspot_start_epoch', default=15, type=int)
        self.parser.add_argument('--hotspot_ramp_epochs', default=80, type=int)
        self.parser.add_argument('--eval_metric', default=['NRMS', 'SSIM', 'NMAE', 'F1', 'R2'],
                                 nargs='+')
        self.parser.add_argument('--threshold', default=0.9885, type=float,
                                 help='Fixed binarization threshold when f1_mode=fixed.')
        self.parser.add_argument('--f1_mode', default='top10', choices=['top10', 'fixed'],
                                 help='F1 hotspot rule: top10=DATE top-10%% GT tiles; fixed=scalar threshold.')
        self.parser.add_argument('--f1_top_frac', default=0.1, type=float,
                                 help='Hotspot fraction for f1_mode=top10 (0.1 → 90th percentile).')

    def get_remainder(self):
        task = self._task_name()
        if task == 'irdrop_mavi':
            self._add_irdrop_common_args()
            self.parser.add_argument('--model_type', default='MAVI')

        elif task == 'irdrop_mavi_attention':
            self._add_irdrop_common_args()
            self.parser.add_argument('--model_type', default='MAVI_Attention')

        elif task == 'irdrop_mavi_dual':
            self._add_irdrop_common_args()
            self.parser.add_argument('--model_type', default='MAVI_Dual')
            self.parser.add_argument('--spatial_channels', default=4, type=int)

        elif task == 'irdrop_mavi_tsde':
            self._add_irdrop_common_args()
            self.parser.set_defaults(edge_weight=0.1)
            self.parser.set_defaults(eval_metric=['NRMS', 'SSIM', 'NMAE', 'R2', 'PEAR'])
            self.parser.add_argument('--model_type', default='MAVI_TSDE')
            self.parser.add_argument('--spatial_channels', default=4, type=int)
            self.parser.add_argument('--base_channels', default=64, type=int)
            self.parser.add_argument('--cbam_reduction', default=16, type=int)
            self.parser.add_argument('--cbam_kernel_size', default=7, type=int)
            self.parser.add_argument('--fuse_residual_scale', default=0.25, type=float,
                                     help='Initial/learnable scale for TSAF residual in decoder')
            self.parser.add_argument('--skip_compress_ratio', default=0.5, type=float,
                                     help='Skip channel ratio in decoder (0.5 saves VRAM)')
            self.parser.add_argument('--output_mode', default='residual',
                                     choices=['residual', 'fusion', 'legacy'],
                                     help='IR-drop output head: residual|fusion|legacy')

        else:
            raise ValueError(f'Unknown task: {task!r}')
