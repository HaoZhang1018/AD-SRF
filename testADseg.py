#!/usr/bin/env python
# -*- coding: utf-8 -*-
# test_AD.py

import argparse
import warnings
import itertools
import os
import os.path as osp
import sys
import time
import torch.nn.functional as F
import mmcv
import torch
import torch.nn as nn
import torchvision
import numpy as np
import cv2  
from mmcv.utils.parrots_wrapper import SyncBatchNorm
from tqdm import tqdm
from mmengine.dist import get_dist_info, init_dist, is_main_process
from mmengine import Config, DictAction
from mmseg.core import build_optimizer
from mmengine.runner import set_random_seed
from mmengine.dist import collect_results_cpu, collect_results_gpu
from mmseg.models import build_segmentor
from collections import defaultdict
from mmseg.utils import build_ddp, build_dp, get_root_logger
from utils.tools import clahe
from models import FusionNet
from models.generator import GeneratorResnetWrapper as Generator
from models.generator.G_F import generate_grad_box , create_patch_index_map



def custom_collate_fn(batch):
    collated_batch = {}
    keys = batch[0].keys()

    for key in keys:
        if key == 'img_metas' or key == 'fn' or isinstance(batch[0][key], str):
            collated_batch[key] = [d[key] for d in batch]
        else:
            tensor_list = [d[key] for d in batch]
            try:
                collated_batch[key] = torch.stack(tensor_list, 0)
            except Exception as e:
                print(f"Error stacking tensor for key '{key}': {e}")
                collated_batch[key] = tensor_list

    return collated_batch


def set_requires_grad(models, requires_grad=True):
    if not isinstance(models, list):
        models = [models]
    for model in models:
        if model is not None:
            for param in model.parameters():
                param.requires_grad = requires_grad


def parse_args():
    parser = argparse.ArgumentParser(description='')
    parser.add_argument('config', help='Path to the testing configuration file')
    
    parser.add_argument(
        '--checkpoint', 
        required=True, 
        help='Path to the checkpoint .pth file containing generator_model_A and generator_model_D'
    )
    
    parser.add_argument('--work-dir', help='Directory to save logs and visualization results')
    
    group_gpus = parser.add_mutually_exclusive_group()
    group_gpus.add_argument('--gpus', type=int, help='Number of GPUs to use')
    group_gpus.add_argument('--gpu-ids', type=int, nargs='+', help='IDs of GPUs to use')
    parser.add_argument('--seed', type=int, default=None, help='Random seed')
    parser.add_argument('--deterministic', action='store_true', help='Whether to set deterministic options')
    parser.add_argument('--options', nargs='+', action=DictAction, help='Custom options')
    parser.add_argument('--launcher', choices=['none', 'pytorch', 'slurm', 'mpi'], default='none', help='Job launcher')
    parser.add_argument('--local_rank', '--local-rank', type=int, default=0)
    args = parser.parse_args()
    if 'LOCAL_RANK' not in os.environ:
        os.environ['LOCAL_RANK'] = str(args.local_rank)

    return args

def run_validation(seg_model, generator_A_model, generator_D_model, fusion_model, val_loader, val_dataset, cfg, distributed, logger, epoch, writer):

    seg_module = seg_model 
    gen_D_module = generator_D_model.module if distributed else generator_D_model
    gen_A_module = generator_A_model.module if distributed else generator_A_model

    seg_module.eval()
    gen_D_module.eval()
    gen_A_module.eval()

    results_D, results_A, results_AD = [], [], []
    
    if is_main_process():
        logger.info(f"Starting testing...")
        prog_bar = mmcv.ProgressBar(len(val_loader))

    for i, data in enumerate(val_loader):
        modal_x = data['modal_x'].to(cfg.device, non_blocking=True)
        modal_y = data['modal_y'].to(cfg.device, non_blocking=True)
        img_metas = data['img_metas'] 

        with torch.no_grad():
            fused_image = fusion_model(modal_x, modal_y)

            with torch.set_grad_enabled(True):
                index_tensor, _, _ = create_patch_index_map(
                    img_height=fused_image.shape[-2], img_width=fused_image.shape[-1],
                    filterSize=cfg.generator_filter_size, stride=cfg.generator_stride,
                    batch_size=fused_image.shape[0], device=fused_image.device
                )
                grad_tensor = generate_grad_box(
                    model_type='res50', img_tensor=fused_image, img_height=fused_image.shape[-2],
                    img_width=fused_image.shape[-1], index_tensor=index_tensor,
                    filterSize=cfg.generator_filter_size, use_tk_selection=True, tk_value=cfg.tk_value
                )

            _, _, _, _, maskA = gen_A_module(modal_x, modal_y, grad=grad_tensor)
            _, _, _, _, maskD = gen_D_module(modal_x, modal_y, grad=grad_tensor)

            maskAD = maskA + maskD
            
            fused_image = clahe(fused_image)
            enhanced_image_D_clahe = fused_image + maskD
            enhanced_image_A_clahe = fused_image + maskA
            enhanced_image_AD_clahe = fused_image + maskAD 

            result_D = seg_model(img=[enhanced_image_D_clahe], img_metas=[img_metas], return_loss=False)
            result_A = seg_model(img=[enhanced_image_A_clahe], img_metas=[img_metas], return_loss=False)
            result_AD = seg_model(img=[enhanced_image_AD_clahe], img_metas=[img_metas], return_loss=False)

        results_D.extend(result_D)
        results_A.extend(result_A)
        results_AD.extend(result_AD)

        if is_main_process():
            prog_bar.update()

    if distributed:
        torch.distributed.barrier()
        gathered_results_D = collect_results_cpu(results_D, len(val_dataset))
        gathered_results_A = collect_results_cpu(results_A, len(val_dataset))
        gathered_results_AD = collect_results_cpu(results_AD, len(val_dataset))
    else:
        gathered_results_D = results_D
        gathered_results_A = results_A
        gathered_results_AD = results_AD

    all_metrics = {}
    if is_main_process():
        logger.info(f'\n Validation: Evaluating segmentation metrics...')

        def process_and_log_metrics(metrics_dict, case_suffix, logger, writer, epoch):
            summary_metrics = {}
            detail_metrics = {}
            for k, v in metrics_dict.items():
                if isinstance(v, np.ndarray) and v.ndim > 0:
                    detail_metrics[k] = v
                else:
                    summary_metrics[k] = v
            
            summary_str = ", ".join([f"{k}: {float(v):.4f}" for k, v in summary_metrics.items()])
            logger.info(f"--- Metrics for {case_suffix} ---")
            logger.info(f"  Summary: {summary_str}")
            
            for metric_name, metric_array in detail_metrics.items():
                array_str = np.array2string(metric_array, formatter={'float_kind': lambda x: f"{x:.4f}"})
                logger.info(f"  - Per-class {metric_name}: {array_str}")

            if writer:
                for key, value in summary_metrics.items():
                    writer.add_scalar(f'Validation/{case_suffix}_{key}', float(value), epoch)
            
            return {f"{k}_{case_suffix}": float(v) for k, v in summary_metrics.items()}

        metrics_D = val_dataset.evaluate(gathered_results_D, metric='mIoU', logger=None)
        summary_metrics_D = process_and_log_metrics(metrics_D, 'D', logger, writer, epoch)
        all_metrics.update(summary_metrics_D)

        metrics_A = val_dataset.evaluate(gathered_results_A, metric='mIoU', logger=None)
        summary_metrics_A = process_and_log_metrics(metrics_A, 'A', logger, writer, epoch)
        all_metrics.update(summary_metrics_A)
        
        metrics_AD = val_dataset.evaluate(gathered_results_AD, metric='mIoU', logger=None)
        summary_metrics_AD = process_and_log_metrics(metrics_AD, 'AD', logger, writer, epoch)
        all_metrics.update(summary_metrics_AD)
        
    gen_D_module.train()
    gen_A_module.train()
    
    return all_metrics

def main():
    args = parse_args()

    cfg = Config.fromfile(args.config)
    if args.options is not None:
        cfg.merge_from_dict(args.options)

    if cfg.get('cudnn_benchmark', False):
        torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.benchmark = True
    if args.work_dir is not None:
        cfg.work_dir = args.work_dir
    elif cfg.get('work_dir', None) is None:
        cfg.work_dir = osp.join('./work_dirs', osp.splitext(osp.basename(args.config))[0])

    if args.gpu_ids is not None:
        cfg.gpu_ids = args.gpu_ids
    else:
        cfg.gpu_ids = range(1) if args.gpus is None else range(args.gpus)

    cfg.device = 'cuda'
    if args.launcher == 'none':
        distributed = False
    else:
        distributed = True
        init_dist(args.launcher, **cfg.dist_params)
        _, world_size = get_dist_info()
        cfg.gpu_ids = range(world_size)

    mmcv.mkdir_or_exist(osp.abspath(cfg.work_dir))
    
    timestamp = time.strftime('%Y%m%d_%H%M%S', time.localtime())
    log_file = osp.join(cfg.work_dir, f'test_log_{timestamp}.log')
    logger = get_root_logger(log_file=log_file, log_level=cfg.log_level)

    writer = None

    meta = dict()
    logger.info(f'Distributed testing: {distributed}')
    logger.info(f'Config:\n{cfg.pretty_text}')

    if args.seed is not None:
        logger.info(f'Set random seed to {args.seed}, deterministic: {args.deterministic}')
        set_random_seed(args.seed, deterministic=args.deterministic)
    cfg.seed = args.seed
    meta['seed'] = args.seed
    

    logger.info("loading fusionnet...")
    fusion_model = FusionNet(cfg.img_size, cfg.fusion_model)
    fusion_checkpoint = torch.load(cfg.fusion_ckpt_path, map_location='cpu')['model']
    fusion_model.load_state_dict(fusion_checkpoint, strict=True)
    logger.info(f"successfully load fusionnet ckpt from {cfg.fusion_ckpt_path}..")
    fusion_model.to(cfg.device)
    set_requires_grad(fusion_model, False)
    fusion_model.eval()

    logger.info("loading segnet...")
    seg_model = build_segmentor(
        cfg.seg_model,
        train_cfg=cfg.get('train_cfg'),
        test_cfg=cfg.get('test_cfg'))
    
    seg_checkpoint = torch.load(cfg.seg_ckpt_path, map_location='cpu')
    if 'state_dict' in seg_checkpoint:
        seg_checkpoint = seg_checkpoint['state_dict']
    seg_model.load_state_dict(seg_checkpoint, strict=True)
    logger.info(f"successfully load baseline segnet ckpt {cfg.seg_ckpt_path}")

    logger.info("initializing generator D (Defender)...")
    generator_D_model = Generator(eps=cfg.generator_D_eps)
    
    logger.info("initializing generator A (Attacker)...")
    generator_A_model = Generator(eps=cfg.generator_A_eps)

    logger.info(f"Loading models from trained checkpoint: {args.checkpoint}")
    try:
        checkpoint = torch.load(args.checkpoint, map_location='cpu')
        
        def load_state_from_ckpt(ckpt_data, key_prefix):
            key1 = f'{key_prefix}_model' 
            key2 = f'generator_model_{key_prefix}' 
            
            if key1 in ckpt_data:
                return ckpt_data[key1]
            elif key2 in ckpt_data:
                return ckpt_data[key2]
            else:
                if 'model' in ckpt_data:
                    return ckpt_data['model']
                elif 'state_dict' in ckpt_data:
                    return ckpt_data['state_dict']
            return None 

        state_A = load_state_from_ckpt(checkpoint, 'A')
        state_D = load_state_from_ckpt(checkpoint, 'D')
        
        if 'generator_model_A' in checkpoint:
             state_A = checkpoint['generator_model_A']
        if 'generator_model_D' in checkpoint:
             state_D = checkpoint['generator_model_D']

        if state_A is None or state_D is None:
            raise KeyError(f"Checkpoint {args.checkpoint} does not seem to contain valid keys for generator_A or generator_D.")

        generator_A_model.load_state_dict(state_A, strict=True)
        generator_D_model.load_state_dict(state_D, strict=True)
        logger.info("Successfully loaded both generators (A and D) from checkpoint.")

        if 'seg_model' in checkpoint:
            seg_model.load_state_dict(checkpoint['seg_model'], strict=True)
            logger.info("Successfully loaded FINETUNED seg_model weights from checkpoint. 🚀")
        else:
            logger.warning("⚠️ No 'seg_model' found in checkpoint! Using baseline weights instead.")

    except Exception as e:
        logger.error(f"Failed to load models from {args.checkpoint}. Error: {e}")
        return

    set_requires_grad(seg_model, False)
    seg_model.eval()
    seg_model.to(cfg.device)

    from datasets import Train_pipline
    if cfg.datasets.dataset_name == "MFNetEnhance":
        from datasets import MFNetEnhanceDataset as RGBXDataset
    elif cfg.datasets.dataset_name == "FMBEnhance":
        from datasets import FMBEnhanceDataset as RGBXDataset
    else:
        raise ValueError(f"Unknown dataset name: {cfg.datasets.dataset_name}")

    val_process = Train_pipline(cfg)
    val_dataset = RGBXDataset(cfg, val_process, stage="val")
    if distributed:
        val_sampler = torch.utils.data.distributed.DistributedSampler(val_dataset, shuffle=False)
    else:
        val_sampler = None

    val_loader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=cfg.train.batch_size if not distributed else cfg.train.batch_size // len(cfg.gpu_ids),
        num_workers=cfg.train.num_workers,
        drop_last=False,
        shuffle=False,
        pin_memory=True,
        sampler=val_sampler,
        collate_fn=custom_collate_fn
    )
    if args.local_rank == 0:
        logger.info(f'num of val dataset: {len(val_dataset)}')
    

    if distributed:
        find_unused_parameters = cfg.get('find_unused_parameters', True)
        generator_D_model = build_ddp(
            generator_D_model, cfg.device, device_ids=[int(os.environ['LOCAL_RANK'])],
            broadcast_buffers=False, find_unused_parameters=find_unused_parameters)
        generator_A_model = build_ddp(
            generator_A_model, cfg.device, device_ids=[int(os.environ['LOCAL_RANK'])],
            broadcast_buffers=False, find_unused_parameters=find_unused_parameters)
        setattr(generator_D_model, '_use_replicated_tensor_module', False)
        setattr(generator_A_model, '_use_replicated_tensor_module', False)
    else:
        if len(cfg.gpu_ids) > 1:
            logger.info(f"Using MMDataParallel for {len(cfg.gpu_ids)} GPUs.")
            generator_D_model = build_dp(generator_D_model, cfg.device, device_ids=cfg.gpu_ids)
            generator_A_model = build_dp(generator_A_model, cfg.device, device_ids=cfg.gpu_ids)
        else:
            logger.info("Using single GPU, skipping DataParallel wrapper.")
            generator_D_model.to(cfg.device)
            generator_A_model.to(cfg.device)

    
    logger.info("--- Starting Evaluation ---")
            
    metrics = run_validation(
        seg_model=seg_model, 
        generator_A_model=generator_A_model,
        generator_D_model=generator_D_model,
        fusion_model=fusion_model,
        val_loader=val_loader, 
        val_dataset=val_dataset, 
        cfg=cfg, 
        distributed=distributed,
        logger=logger, 
        epoch=1, 
        writer=None 
    )

    if is_main_process():
        logger.info("--- Final Evaluation Metrics ---")
        if metrics:
            for key, value in metrics.items():
                logger.info(f"  {key}: {value:.6f}")
        else:
            logger.warning("No metrics received from validation process.")
    
    logger.info("--- Test Run Finished ---")
    
if __name__ == '__main__':
    main()