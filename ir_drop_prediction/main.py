# Copyright 2022 CircuitNet. All rights reserved.
"""IR-Drop training and evaluation entry point.

Usage:
    python main.py --arg_file configs/mavi_tsde_m1_m8_n28.json          # train
    python main.py --arg_file configs/mavi_tsde_m1_m8_n28.json --test_only

Loads hyperparameters from JSON (overridden by explicit CLI flags), builds
MAVI-family models, runs AdamW + cosine LR training with periodic checkpoint
and test-set evaluation.
"""

import copy
import json
import os
import os.path as osp
import sys
from functools import partial
from math import cos, pi

import torch
import torch.optim as optim
from tqdm import tqdm

from datasets.build_dataset import build_dataset
from models.build_model import build_model
from utils.configs import Parser
from utils.losses import build_loss
from utils.metrics import build_metric, f1_confusion, f1_from_confusion, _f1_eval_kwargs
from utils.visualization import save_compare_image


def checkpoint(model, epoch, save_path):
    if not os.path.exists(save_path):
        os.makedirs(save_path)
    model_out_path = f"./{save_path}/model_epochs_{epoch}.pth"
    torch.save({'state_dict': model.state_dict()}, model_out_path)
    print("Checkpoint saved to {}".format(model_out_path))


class CosineRestartLr(object):
    def __init__(self,
                 base_lr,
                 periods,
                 restart_weights=[1],
                 min_lr=None,
                 min_lr_ratio=None):
        self.periods = periods
        self.min_lr = min_lr
        self.min_lr_ratio = min_lr_ratio
        self.restart_weights = restart_weights
        super().__init__()

        self.cumulative_periods = [
            sum(self.periods[0:i + 1]) for i in range(0, len(self.periods))
        ]

        self.base_lr = base_lr

    def annealing_cos(self, start: float,
                      end: float,
                      factor: float,
                      weight: float = 1.) -> float:
        cos_out = cos(pi * factor) + 1
        return end + 0.5 * weight * (start - end) * cos_out

    def get_position_from_periods(self, iteration: int, cumulative_periods):
        for i, period in enumerate(cumulative_periods):
            if iteration < period:
                return i
        raise ValueError(f'Current iteration {iteration} exceeds '
                         f'cumulative_periods {cumulative_periods}')

    def get_lr(self, step, base_lr: float):
        target_lr = self.min_lr

        idx = self.get_position_from_periods(step, self.cumulative_periods)
        current_weight = self.restart_weights[idx]
        nearest_restart = 0 if idx == 0 else self.cumulative_periods[idx - 1]
        current_periods = self.periods[idx]

        alpha = min((step - nearest_restart) / current_periods, 1)
        return self.annealing_cos(base_lr, target_lr, alpha, current_weight)

    def _set_lr(self, optimizer, lr_groups):
        if isinstance(optimizer, dict):
            for k, optim_item in optimizer.items():
                for param_group, lr in zip(optim_item.param_groups, lr_groups[k]):
                    param_group['lr'] = lr
        else:
            for param_group, lr in zip(optimizer.param_groups, lr_groups):
                param_group['lr'] = lr

    def get_regular_lr(self, step):
        return [self.get_lr(step, _base_lr) for _base_lr in self.base_lr]

    def set_init_lr(self, optimizer):
        for group in optimizer.param_groups:
            group.setdefault('initial_lr', group['lr'])
            self.base_lr = [group['initial_lr'] for group in optimizer.param_groups]


def build_options():
    argp = Parser()
    arg = argp.parser.parse_args()
    cli = vars(arg)
    if arg.arg_file is None:
        return cli

    with open(arg.arg_file, 'rt') as f:
        arg_dict = json.load(f)
    # Fill missing keys from parser defaults; only explicit CLI flags override arg.json.
    for action in argp.parser._actions:
        dest = action.dest
        if dest in ('help', 'arg_file'):
            continue
        if dest not in arg_dict:
            arg_dict[dest] = cli[dest]
        opts = [o for o in action.option_strings if o.startswith('--')]
        if any(o in sys.argv for o in opts):
            arg_dict[dest] = cli[dest]
    return arg_dict


def build_train_dataset(arg_dict):
    train_opt = copy.deepcopy(arg_dict)
    train_opt['ann_file'] = train_opt['ann_file_train']
    train_opt['test_mode'] = False
    return build_dataset(train_opt)


def build_test_dataset(arg_dict):
    test_opt = copy.deepcopy(arg_dict)
    test_opt['ann_file'] = test_opt['ann_file_test']
    test_opt['test_mode'] = True
    test_bs = test_opt.get('test_batch_size') or test_opt.get('batch_size', 1)
    test_opt['batch_size'] = int(test_bs)
    return build_dataset(test_opt)


def build_eval_metrics(arg_dict):
    metrics = {}
    for metric in arg_dict['eval_metric']:
        func = build_metric(metric)
        if metric.upper() == 'F1':
            func = partial(func, **_f1_eval_kwargs(arg_dict))
        metrics[metric] = func
    return metrics


def hotspot_scale_for_epoch(epoch, start_epoch, ramp_epochs):
    """Linear ramp: 0 before start_epoch, then 0->1 over ramp_epochs."""
    if start_epoch <= 0 or epoch < start_epoch:
        return 0.0
    if ramp_epochs <= 0:
        return 1.0
    return min(1.0, (epoch - start_epoch + 1) / ramp_epochs)


def get_checkpoint_epoch(pretrained_path):
    if pretrained_path is None:
        return 0

    filename = os.path.splitext(os.path.basename(pretrained_path))[0]
    if filename.startswith('model_epochs_'):
        return int(filename.replace('model_epochs_', ''))
    return 0


def _accumulate_metrics(metric_funcs, target, prediction, arg_dict,
                        avg_metrics, f1_totals, use_micro_f1):
    metric_prediction = prediction.squeeze(1)
    for metric, metric_func in metric_funcs.items():
        if metric == 'F1' and use_micro_f1:
            tp, fp, fn = f1_confusion(
                target.cpu(), metric_prediction.cpu(),
                **_f1_eval_kwargs(arg_dict))
            f1_totals['tp'] += tp
            f1_totals['fp'] += fp
            f1_totals['fn'] += fn
            continue
        metric_value = metric_func(target.cpu(), metric_prediction.cpu())
        if metric_value != 1:
            avg_metrics[metric] += metric_value


def _finalize_metrics(avg_metrics, metrics, f1_totals, use_micro_f1, dataset_len):
    if use_micro_f1:
        avg_metrics['F1'] = f1_from_confusion(
            f1_totals['tp'], f1_totals['fp'], f1_totals['fn'])
    return avg_metrics


def _print_eval_results(title, avg_metrics, metrics, f1_totals, use_micro_f1,
                        arg_dict, dataset_len):
    print(title)
    for metric, avg_metric in avg_metrics.items():
        if metric == 'F1' and use_micro_f1:
            f1_tag = (
                'top{:.0f}% GT tiles'.format(
                    float(arg_dict.get('f1_top_frac', 0.1)) * 100)
                if arg_dict.get('f1_mode', 'top10') == 'top10'
                else 'threshold={}'.format(arg_dict['threshold']))
            print("===> Avg. {}: {:.6f} (micro, {})".format(
                metric, avg_metrics['F1'], f1_tag))
        else:
            denom = dataset_len if metric in metrics else 1
            print("===> Avg. {}: {:.4f}".format(metric, avg_metric / denom))


def evaluate(model, dataset, arg_dict, epoch):
    """Evaluate on *dataset*."""
    was_training = model.training
    model.eval()

    metrics = build_eval_metrics(arg_dict)
    metric_funcs = metrics
    avg_metrics = {k: 0 for k in metrics}
    f1_totals = {'tp': 0, 'fp': 0, 'fn': 0}
    use_micro_f1 = 'F1' in metrics

    image_save_dir = os.path.join(
        arg_dict['save_path'], 'test_images_pred', f'epoch_{epoch}')
    saved_images = 0

    n_samples = 0
    with torch.no_grad():
        with tqdm(total=len(dataset)) as bar:
            for feature, label, label_path in dataset:
                if arg_dict['cpu']:
                    input_data, target = feature, label
                else:
                    input_data, target = feature.cuda(), label.cuda()

                prediction = model(input_data)

                batch_size = input_data.size(0)
                for i in range(batch_size):
                    t_i = target[i:i + 1]
                    pred_i = prediction[i:i + 1]
                    metric_pred_i = (
                        pred_i.squeeze(1) if pred_i.dim() == 4 else pred_i
                    )

                    _accumulate_metrics(
                        metric_funcs, t_i, pred_i,
                        arg_dict, avg_metrics, f1_totals, use_micro_f1)
                    n_samples += 1

                    if saved_images < 10:
                        path_i = (
                            label_path[i]
                            if isinstance(label_path, (list, tuple))
                            else label_path
                        )
                        label_name = osp.splitext(osp.basename(path_i))[0]
                        compare_path = osp.join(
                            image_save_dir,
                            '{:02d}_{}_compare.png'.format(
                                saved_images, label_name),
                        )
                        save_compare_image(metric_pred_i, t_i, compare_path)
                        saved_images += 1

                bar.update(1)

    dataset_len = n_samples
    avg_metrics = _finalize_metrics(
        avg_metrics, metrics, f1_totals, use_micro_f1, dataset_len)

    _print_eval_results(
        "===> Test Epoch[{}]".format(epoch),
        avg_metrics, metrics, f1_totals, use_micro_f1, arg_dict, dataset_len)

    if was_training:
        model.train()


def main():
    arg_dict = build_options()

    if not os.path.exists(arg_dict['save_path']):
        os.makedirs(arg_dict['save_path'])
    with open(os.path.join(arg_dict['save_path'], 'arg.json'), 'wt') as f:
        json.dump(arg_dict, f, indent=4)

    test_only = bool(arg_dict.get('test_only'))

    print('===> Loading datasets')
    if test_only:
        test_dataset = build_test_dataset(arg_dict)
    else:
        train_dataset = build_train_dataset(arg_dict)
        test_dataset = build_test_dataset(arg_dict)

    print('===> Building model (task={}, model_type={})'.format(
        arg_dict.get('task'), arg_dict.get('model_type')))
    model_opt = copy.deepcopy(arg_dict)
    model_opt['test_mode'] = test_only
    model = build_model(model_opt)
    if not arg_dict['cpu']:
        model = model.cuda()

    if test_only:
        if arg_dict['pretrained'] is None:
            raise ValueError('Please set --pretrained when using --test_only.')
        test_bs = arg_dict.get('test_batch_size') or arg_dict.get('batch_size', 1)
        print(f'===> Test loader: batch_size={test_bs}, '
              f'batches={len(test_dataset)}, samples={len(test_dataset.dataset)}')
        checkpoint_epoch = get_checkpoint_epoch(arg_dict['pretrained'])
        evaluate(model, test_dataset, arg_dict, checkpoint_epoch)
        return

    loss_opt = copy.deepcopy(arg_dict)
    criterion = build_loss(loss_opt)
    optimizer = optim.AdamW(
        model.parameters(),
        lr=arg_dict['lr'],
        betas=(0.9, 0.999),
        weight_decay=arg_dict['weight_decay'])

    max_epochs = arg_dict['max_epochs']
    iters_per_epoch = len(train_dataset)
    total_steps = max_epochs * iters_per_epoch
    cosine_lr = CosineRestartLr(arg_dict['lr'], [total_steps], [1], 1e-7)
    cosine_lr.set_init_lr(optimizer)

    start_epoch = get_checkpoint_epoch(arg_dict.get('pretrained'))
    global_step = start_epoch * iters_per_epoch
    if start_epoch > 0:
        print(f'===> Resuming from epoch {start_epoch + 1} '
              f'(loaded {arg_dict["pretrained"]}, global_step={global_step})')

    checkpoint_epoch_freq = arg_dict.get('checkpoint_epoch_freq', 3)
    eval_epoch_freq = arg_dict['eval_epoch_freq']
    hotspot_start = int(arg_dict.get('hotspot_start_epoch', 0) or 0)
    hotspot_ramp = int(arg_dict.get('hotspot_ramp_epochs', 0) or 0)
    use_hotspot_ramp = arg_dict.get('loss_type') == 'IRDropHybridLoss'

    for epoch in range(start_epoch + 1, max_epochs + 1):
        epoch_loss = 0
        hotspot_scale = (
            hotspot_scale_for_epoch(epoch, hotspot_start, hotspot_ramp)
            if use_hotspot_ramp else 1.0
        )

        model.train()
        with tqdm(total=iters_per_epoch) as bar:
            for feature, label, _ in train_dataset:
                if bar.n >= iters_per_epoch:
                    break

                if arg_dict['cpu']:
                    input_data, target = feature, label
                else:
                    input_data, target = feature.cuda(), label.cuda()

                regular_lr = cosine_lr.get_regular_lr(global_step)
                cosine_lr._set_lr(optimizer, regular_lr)

                prediction = model(input_data)

                optimizer.zero_grad()
                if use_hotspot_ramp:
                    pixel_loss = criterion(
                        prediction, target, hotspot_scale=hotspot_scale)
                else:
                    pixel_loss = criterion(prediction, target)

                epoch_loss += pixel_loss.item()
                pixel_loss.backward()
                optimizer.step()

                global_step += 1
                bar.update(1)

        log_msg = "===> Epoch[{}]({}/{}): Loss: {:.4f}".format(
            epoch, epoch, max_epochs, epoch_loss / iters_per_epoch)
        if use_hotspot_ramp:
            log_msg += "  hotspot_scale: {:.3f}".format(hotspot_scale)
        print(log_msg)

        if epoch % checkpoint_epoch_freq == 0:
            checkpoint(model, epoch, arg_dict['save_path'])
        if epoch % eval_epoch_freq == 0:
            evaluate(model, test_dataset, arg_dict, epoch)


if __name__ == "__main__":
    main()
