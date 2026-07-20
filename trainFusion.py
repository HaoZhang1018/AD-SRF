import argparse
import warnings
import copy
import os
import os.path as osp
import sys
import time
import random
from tqdm import tqdm

import numpy as np

import mmcv
import torch
# from mmengine.runner import  init_dist
from mmcv.utils import Config, DictAction, get_git_hash

from mmseg import __version__, digit_version
from mmengine.dist import get_dist_info, init_dist, is_main_process
from mmseg.apis import set_random_seed
from mmseg.datasets import build_dataset, build_dataloader
from mmseg.utils import collect_env, get_root_logger, build_ddp, build_dp
from mmseg.core import DistEvalHook, EvalHook, build_optimizer

from utils.lr_policy import WarmUpPolyLR
from utils.losses import fusion_loss

def parse_args():
    parser = argparse.ArgumentParser(description='Train a segmentor')
    parser.add_argument('config', help='train config file path')
    parser.add_argument('--work-dir', help='the dir to save logs and models')
    parser.add_argument(
        '--load-from', help='the checkpoint file to load weights from')
    parser.add_argument(
        '--resume-from', help='the checkpoint file to resume from')
    parser.add_argument(
        '--no-validate',
        action='store_true',
        help='whether not to evaluate the checkpoint during training')
    group_gpus = parser.add_mutually_exclusive_group()
    group_gpus.add_argument(
        '--gpus',
        type=int,
        help='number of gpus to use '
        '(only applicable to non-distributed training)')
    group_gpus.add_argument(
        '--gpu-ids',
        type=int,
        nargs='+',
        help='ids of gpus to use '
        '(only applicable to non-distributed training)')
    parser.add_argument('--seed', type=int, default=None, help='random seed')
    parser.add_argument(
        '--deterministic',
        action='store_true',
        help='whether to set deterministic options for CUDNN backend.')
    parser.add_argument(
        '--options', nargs='+', action=DictAction, help='custom options')
    parser.add_argument(
        '--drop-path',
        default=-1,
        type=float,
        help='drop-path-rate of the backbone network')
    parser.add_argument(
        '--freeze-bn',
        action='store_true',
        default=False,
        help='freeze the BN layer of the backbone model during training')
    parser.add_argument(
        '--amp',
        action='store_true',
        default=False,
        help='mixed precision training')
    parser.add_argument(
        '--launcher',
        choices=['none', 'pytorch', 'slurm', 'mpi'],
        default='none',
        help='job launcher')
    parser.add_argument('--local_rank', '--local-rank', type=int, default=0)
    args = parser.parse_args()
    if 'LOCAL_RANK' not in os.environ:
        os.environ['LOCAL_RANK'] = str(args.local_rank)

    return args


def main():
    args = parse_args()

    cfg = Config.fromfile(args.config)
    if args.options is not None:
        cfg.merge_from_dict(args.options)
    if cfg.get('cudnn_benchmark', False):
        torch.backends.cudnn.benchmark = True
    
    if args.work_dir is not None:
        cfg.work_dir = args.work_dir
    elif cfg.get('work_dir', None) is None:
        cfg.work_dir = osp.join('./work_dirs', osp.splitext(osp.basename(args.config))[0])

    if args.load_from is not None:
        cfg.load_from = args.load_from
    if args.resume_from is not None:
        cfg.resume_from = args.resume_from
    if args.gpu_ids is not None:
        cfg.gpu_ids = args.gpu_ids
    else:
        cfg.gpu_ids = range(1) if args.gpus is None else range(args.gpus)

    if args.drop_path >= 0:
        try:
            cfg.model.backbone.drop_path_rate = args.drop_path
        except:
            logger.info('drop_path is not defined in the config file')  
 
    if args.freeze_bn:
        try:
            cfg.model.backbone.freeze_bn = True
        except:
            logger.info('freeze_bn is not defined in the config file')    
    
    if args.amp:
        loss_scale = 'dynamic'
        if cfg.get('fp16', None) is None:
            cfg.fp16 = dict()
        else:
            warnings.warn('fp16 has been defined in the config file')
        cfg.optimizer_config.type = 'Fp16OptimizerHook'
        cfg.optimizer_config.loss_scale = loss_scale

    # init distributed env first, since logger depends on the dist info.
    cfg.device = 'cuda'
    if args.launcher == 'none':
        distributed = False
    else:
        distributed = True
        init_dist(args.launcher, **cfg.dist_params)
    if distributed:
        rank, world_size = get_dist_info()
        num_gpus = world_size
    else:
        num_gpus = len(cfg.gpu_ids)
    # create work_dir
    mmcv.mkdir_or_exist(osp.abspath(cfg.work_dir))
    # dump config
    cfg.dump(osp.join(cfg.work_dir, osp.basename(args.config)))
    # init the logger before other steps
    timestamp = time.strftime('%Y%m%d_%H%M%S', time.localtime())
    log_file = osp.join(cfg.work_dir, f'{timestamp}.log')
    logger = get_root_logger(log_file=log_file, log_level=cfg.log_level)
    
    # init the meta dict to record some important information such as
    # environment info and seed, which will be logged
    meta = dict()
    # log env info
    env_info_dict = collect_env()
    env_info = '\n'.join([f'{k}: {v}' for k, v in env_info_dict.items()])
    dash_line = '-' * 60 + '\n'
    logger.info('Environment info:\n' + dash_line + env_info + '\n' +
                dash_line)
    meta['env_info'] = env_info

    # log some basic info
    logger.info(f'Distributed training: {distributed}')
    logger.info(f'Config:\n{cfg.pretty_text}')

    # set random seeds
    if args.seed is not None:
        logger.info(f'Set random seed to {args.seed}, deterministic: '
                    f'{args.deterministic}')
        set_random_seed(args.seed, deterministic=args.deterministic)
    cfg.seed = args.seed
    meta['seed'] = args.seed
    meta['exp_name'] = osp.basename(args.config)

    ## model
    
    from models import FusionNet
    model = FusionNet(cfg.img_size, cfg.model)

    logger.info(model)
  
    ## train
    # prepare data loaders
    from datasets import Train_pipline
    if cfg.datasets.dataset_name == "MFNetEnhance":
        from datasets import MFNetEnhanceDataset as RGBXDataset
    elif cfg.datasets.dataset_name == "FMBEnhance":
        from datasets import FMBEnhanceDataset as RGBXDataset

    train_process = Train_pipline(cfg)
    train_dataset = RGBXDataset(cfg, train_process, stage="train")
    if distributed:
        train_sampler = torch.utils.data.distributed.DistributedSampler(train_dataset)
    else:
        train_sampler = None
    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=cfg.train.batch_size if not distributed else cfg.train.batch_size // num_gpus,
        num_workers=cfg.train.num_workers,
        drop_last=True,
        shuffle=False if distributed else True,
        pin_memory=True,
        sampler=train_sampler
        )
    if args.local_rank == 0:
        logger.info(f'Load train datasets numbers: {len(train_dataset)}')

    # put model on devices
    if distributed:
        find_unused_parameters = cfg.get('find_unused_parameters', False)
        # Sets the `find_unused_parameters` parameter in
        # DDP wrapper
        model = build_ddp(
            model,
            cfg.device,
            device_ids=[int(os.environ['LOCAL_RANK'])],
            broadcast_buffers=False,
            find_unused_parameters=find_unused_parameters)
    else:
        if not torch.cuda.is_available():
            assert digit_version(mmcv.__version__) >= digit_version('1.4.4'), \
                'Please use MMCV >= 1.4.4 for CPU training!'
        model = build_dp(model, cfg.device, device_ids=cfg.gpu_ids)

    # build runner
    optimizer = build_optimizer(model, cfg.optimizer)

    # config lr policy
    niters_per_epoch = len(train_dataset) // cfg.train.batch_size # will drop last ones
    total_iteration = cfg.nepochs * niters_per_epoch
    lr_policy = WarmUpPolyLR(cfg.optimizer.lr, cfg.lr_power, total_iteration, niters_per_epoch * cfg.warm_up_epoch)

    # build loss function
    Fusion_loss = fusion_loss(weight=cfg.loss.weight, method=cfg.loss.method)

    # resume training
    state_epoch = 0
    if args.resume_from is not None:
        state_dict = torch.load(args.resume_from, map_location=torch.device('cpu'))
        state_epoch = state_dict['epoch'] + 1
        model.load_state_dict(state_dict['model'], strict=True)
        optimizer.load_state_dict(state_dict['optimizer'])
        if args.local_rank == 0:
            logger.info(f"Resume checkpoint from {args.resume_from}")

    model.train()
    if args.local_rank == 0:
        logger.info('begin trainning:')
    for epoch in range(state_epoch, cfg.nepochs+1):
        bar_format = '{desc}[{elapsed}<{remaining},{rate_fmt}]'
        pbar = tqdm(range(niters_per_epoch), file=sys.stdout,
                    bar_format=bar_format)
        dataloader = iter(train_loader)

        sum_loss = 0
        for idx in pbar:
            minibatch = next(dataloader)
            modal_x = minibatch['modal_x']
            modal_y = minibatch['modal_y']
            label = minibatch['label']
            label_x = minibatch['label_x']
            label_y = minibatch['label_y']
            Mask = minibatch['Mask']

            modal_x = modal_x.cuda(non_blocking=True)
            modal_y = modal_y.cuda(non_blocking=True)
            label = label.cuda(non_blocking=True)
            label_x = label_x.cuda(non_blocking=True)
            label_y = label_y.cuda(non_blocking=True)
            Mask = Mask.cuda(non_blocking=True)

            Fus_res = model(modal_x, modal_y)

            loss = Fusion_loss(Fus_res, label_x, label_y, Mask, label)

            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            current_idx = epoch * niters_per_epoch + idx 
            lr = lr_policy.get_lr(current_idx)

            for i in range(len(optimizer.param_groups)):
                optimizer.param_groups[i]['lr'] = lr

            sum_loss += loss
            print_str = 'Epoch {}/{}'.format(epoch, cfg.nepochs) \
                    + ' Iter {}/{}:'.format(idx + 1, niters_per_epoch) \
                    + ' lr=%.4e' % lr \
                    + ' loss=%.4f total_loss=%.4f' % (loss, (sum_loss / (idx + 1)))
            pbar.set_description(print_str, refresh=False)

        if (distributed and (args.local_rank == 0)) or (not distributed):
            # writer.add_scalar('train_loss', sum_loss / len(pbar), epoch)
    
            latest_epoch_checkpoint = os.path.join(cfg.work_dir, f'latest.pth')
            state_dict = model.module.state_dict()
            checkpoint = {
                'model': state_dict,
                'optimizer': optimizer.state_dict(),
                'epoch': epoch
            }
            torch.save(checkpoint, latest_epoch_checkpoint)

            if (epoch >= cfg.checkpoint.start_epoch) and (epoch % cfg.checkpoint.step == 0) or (epoch == cfg.nepochs):
                current_epoch_checkpoint = os.path.join(cfg.work_dir, f'epoch-{epoch}.pth')
                logger.info("Saving checkpoint to file {}".format(current_epoch_checkpoint))
                torch.save(checkpoint, current_epoch_checkpoint)

            del state_dict, checkpoint

        torch.cuda.empty_cache()


if __name__ == '__main__':
    main()