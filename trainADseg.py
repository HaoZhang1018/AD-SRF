import argparse
import warnings
import itertools
import os
import os.path as osp
import sys
import time
from torch.utils.tensorboard import SummaryWriter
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

from utils.lr_policy import WarmUpPolyLR
from utils.tools import calculate_quantization_loss, calculate_sparsity_loss, calculate_l1_range_loss, clahe
from torchvision.utils import save_image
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


def evaluate_and_get_metrics(seg_model, enhanced_image, seg_label):
    data = {'img': [enhanced_image], 'gt_semantic_seg': [seg_label]}
    with torch.no_grad():
        metrics = seg_model.val_step(data)
    return metrics

def get_current_stage_config(epoch, stages):
    cumulative_epochs = 0
    for i, stage_config in enumerate(stages):
        cumulative_epochs += stage_config['epochs']
        if epoch <= cumulative_epochs:
            return stage_config, i + 1
    return stages[-1], len(stages)

def parse_args():
    parser = argparse.ArgumentParser(description='')
    parser.add_argument('config', help='Path to the training configuration file')
    parser.add_argument('--work-dir', help='Directory to save logs and models')
    parser.add_argument('--generator-D-ckpt', help='(Optional) Path to the pretrained generator D checkpoint')
    parser.add_argument('--generator-A-ckpt', help='(Optional) Path to the pretrained generator A checkpoint')
    parser.add_argument('--resume-from', help='Resume training from a checkpoint')
    parser.add_argument('--no-validate', action='store_true', help='Whether not to perform evaluation during training')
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
    
    seg_module = seg_model.module if distributed else seg_model
    gen_D_module = generator_D_model.module if distributed else generator_D_model
    gen_A_module = generator_A_model.module if distributed else generator_A_model

    seg_module.eval()
    gen_D_module.eval()
    gen_A_module.eval()

    results_D, results_A, results_AD = [], [], []
    
    if is_main_process():
        prog_bar = mmcv.ProgressBar(len(val_loader))

    for i, data in enumerate(val_loader):
        modal_x = data['modal_x'].to(cfg.device, non_blocking=True)
        modal_y = data['modal_y'].to(cfg.device, non_blocking=True)
        img_metas = data['img_metas']

        with torch.no_grad():
            fused_image = fusion_model(modal_x, modal_y)
            fused_image = clahe(fused_image)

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

            enhanced_image_D = fused_image + maskD
            enhanced_image_A = fused_image + maskA
            enhanced_image_AD = fused_image + maskD + maskA
            
            result_D = seg_module(img=[enhanced_image_D], img_metas=[img_metas], return_loss=False)
            result_A = seg_module(img=[enhanced_image_A], img_metas=[img_metas], return_loss=False)
            result_AD = seg_module(img=[enhanced_image_AD], img_metas=[img_metas], return_loss=False)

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
        logger.info(f'\nEpoch [{epoch}] Validation: Evaluating segmentation metrics...')

        def process_and_log_metrics(metrics_dict, case_suffix, logger, writer, epoch):
            summary_metrics = {}
            detail_metrics = {}
            if metrics_dict is None:
                logger.warning(f"Metrics for {case_suffix} are None, skipping logging.")
                return {}
                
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
        
    seg_module.train() 
    gen_D_module.train()
    gen_A_module.train()
    
    return all_metrics


def main():
    args = parse_args()

    cfg = Config.fromfile(args.config)
    if args.options is not None:
        cfg.merge_from_dict(args.options)
        
    if args.deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False 

    if cfg.get('cudnn_benchmark', False):
        torch.backends.cudnn.benchmark = True

    if args.work_dir is not None:
        cfg.work_dir = args.work_dir
    elif cfg.get('work_dir', None) is None:
        cfg.work_dir = osp.join('./work_dirs', osp.splitext(osp.basename(args.config))[0])

    if args.resume_from is not None:
        cfg.resume_from = args.resume_from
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
    cfg.dump(osp.join(cfg.work_dir, osp.basename(args.config)))

    timestamp = time.strftime('%Y%m%d_%H%M%S', time.localtime())
    log_file = osp.join(cfg.work_dir, f'{timestamp}.log')
    logger = get_root_logger(log_file=log_file, log_level=cfg.log_level)

    writer = None
    if (distributed and (args.local_rank == 0)) or (not distributed):
        tf_log_dir = osp.join(cfg.work_dir, 'tf_logs')
        mmcv.mkdir_or_exist(tf_log_dir)
        writer = SummaryWriter(tf_log_dir)
        logger.info(f"TensorBoard logs will be saved to: {tf_log_dir}")

    meta = dict()
    logger.info(f'Distributed training: {distributed}')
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

    logger.info("loading segnet ...")
    seg_model = build_segmentor(
        cfg.seg_model,
        train_cfg=cfg.get('train_cfg'),
        test_cfg=cfg.get('test_cfg'))
    seg_checkpoint = torch.load(cfg.seg_ckpt_path, map_location='cpu')
    seg_model.load_state_dict(seg_checkpoint, strict=True)
    logger.info(f"successfully load segnet ckpt {cfg.seg_ckpt_path}")

    logger.info("initializing generator D (Defender)...")
    generator_D_model = Generator(eps=cfg.generator_D_eps)
    generator_D_ckpt_path = args.generator_D_ckpt or cfg.get('generator_D_ckpt_path')
    if generator_D_ckpt_path:
        generator_D_checkpoint = torch.load(generator_D_ckpt_path, map_location='cpu')
        generator_D_model.load_state_dict(generator_D_checkpoint, strict=True)
        logger.info(f"successfully load generator D ckpt from {generator_D_ckpt_path} ")
    else:
        logger.info("Train the generator D from scratch.")

    logger.info("initializing generator A (Attacker)...")
    generator_A_model = Generator(eps=cfg.generator_A_eps)
    generator_A_ckpt_path = args.generator_A_ckpt or cfg.get('generator_A_ckpt_path')
    if generator_A_ckpt_path:
        generator_A_checkpoint = torch.load(generator_A_ckpt_path, map_location='cpu')
        generator_A_model.load_state_dict(generator_A_checkpoint, strict=True)
        logger.info(f"successfully load generator A ckpt from {generator_A_ckpt_path} ")
    else:
        logger.info("Train the generator A from scratch.")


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

    num_gpus = len(cfg.gpu_ids)
    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=cfg.train.batch_size if not distributed else cfg.train.batch_size // num_gpus,
        num_workers=cfg.train.num_workers,
        drop_last=True,
        shuffle=False if distributed else True,
        pin_memory=True,
        sampler=train_sampler,
        collate_fn=custom_collate_fn
        )
    if args.local_rank == 0:
        logger.info(f'num of training dataset: {len(train_dataset)}')

    val_process = Train_pipline(cfg)
    val_dataset = RGBXDataset(cfg, val_process, stage="val")
    if distributed:
        val_sampler = torch.utils.data.distributed.DistributedSampler(val_dataset, shuffle=False)
    else:
        val_sampler = None

    val_loader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=cfg.train.batch_size if not distributed else cfg.train.batch_size // num_gpus,
        num_workers=cfg.train.num_workers,
        drop_last=False,
        shuffle=False,
        pin_memory=True,
        sampler=val_sampler,
        collate_fn=custom_collate_fn
    )
    if args.local_rank == 0:
        logger.info(f'num of val dataset: {len(val_dataset)}')
        
    seg_model.CLASSES = val_dataset.CLASSES

    seg_model.to(cfg.device)
    if distributed:
        find_unused_parameters = cfg.get('find_unused_parameters', True)
        
        seg_model = build_ddp(
            seg_model, cfg.device, device_ids=[int(os.environ['LOCAL_RANK'])],
            broadcast_buffers=False, find_unused_parameters=find_unused_parameters)
        
        generator_D_model = build_ddp(
            generator_D_model, cfg.device, device_ids=[int(os.environ['LOCAL_RANK'])],
            broadcast_buffers=False, find_unused_parameters=find_unused_parameters)
        generator_A_model = build_ddp(
            generator_A_model, cfg.device, device_ids=[int(os.environ['LOCAL_RANK'])],
            broadcast_buffers=False, find_unused_parameters=find_unused_parameters)
        
        setattr(seg_model, '_use_replicated_tensor_module', False)
        setattr(generator_D_model, '_use_replicated_tensor_module', False)
        setattr(generator_A_model, '_use_replicated_tensor_module', False)
    else:
        if len(cfg.gpu_ids) > 1:
            logger.info(f"Using MMDataParallel for {len(cfg.gpu_ids)} GPUs.")
            seg_model = build_dp(seg_model, cfg.device, device_ids=cfg.gpu_ids)
            generator_D_model = build_dp(generator_D_model, cfg.device, device_ids=cfg.gpu_ids)
            generator_A_model = build_dp(generator_A_model, cfg.device, device_ids=cfg.gpu_ids)
        else:
            logger.info("Using single GPU, skipping DataParallel wrapper.")
            seg_model.to(cfg.device)
            generator_D_model.to(cfg.device)
            generator_A_model.to(cfg.device)


    base_lr_D = cfg.optimizer_D_seg.lr
    if is_main_process():
        logger.info(f"Setting up Optimizer D ")
        logger.info(f"  - Generator D LR: {base_lr_D}")

    optimizer_D = torch.optim.AdamW(
        generator_D_model.parameters(),
        lr=base_lr_D,
        betas=cfg.optimizer_D_seg.betas,
        weight_decay=cfg.optimizer_D_seg.weight_decay,
    )

    base_lr_A = cfg.optimizer_A.lr
    if is_main_process():
        logger.info(f"Setting up Optimizer A (Attacker):")
        logger.info(f"  - Generator A LR: {base_lr_A}")
    
    optimizer_A = torch.optim.AdamW(
        generator_A_model.parameters(),
        lr=base_lr_A,
        betas=cfg.optimizer_A.betas,
        weight_decay=cfg.optimizer_A.weight_decay
    )

    lr_scale = cfg.get('seg_finetune_lr_scale', 0.01) 
    base_lr_seg_finetune = cfg.optimizer_D_seg.lr * lr_scale
    
    if is_main_process():
        logger.info(f"Setting up Optimizer SegNet (Fine-tuning):")
        logger.info(f"  - SegNet Fine-tuning LR: {base_lr_seg_finetune} (Base LR: {cfg.optimizer_D_seg.lr} * Scale: {lr_scale})")
        logger.info("  - [Finetune] Freezing SegNet backbone, only tuning decode_head/auxiliary_head")

    real_seg_model = seg_model.module if (distributed or len(cfg.gpu_ids) > 1) else seg_model

    params_to_optimize = []
    for name, param in real_seg_model.named_parameters():
        if 'backbone' in name:
            param.requires_grad = False
        else:
            param.requires_grad = True
    
    optimizer_seg = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, real_seg_model.parameters()),
        lr=base_lr_seg_finetune,
        betas=cfg.optimizer_D_seg.betas, 
        weight_decay=cfg.optimizer_D_seg.weight_decay 
    )

    total_epochs = cfg.total_epochs
    niters_per_epoch = len(train_dataset) // (cfg.train.batch_size)
    logger.info(f"Total training epochs set to: {total_epochs}")

    scheduler_D = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer_D,
        T_max=total_epochs,
        eta_min=cfg.lr_scheduler_D_seg.eta_min
    )
    scheduler_A = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer_A,
        T_max=total_epochs,
        eta_min=cfg.lr_scheduler_A.eta_min
    )

    scheduler_seg = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer_seg,
        T_max=total_epochs,
        eta_min=cfg.lr_scheduler_D_seg.eta_min * lr_scale 
    )

    state_epoch = 0
    if args.resume_from is not None:
        state_dict = torch.load(args.resume_from, map_location=torch.device('cpu'))
        state_epoch = state_dict['epoch'] + 1
        
        (seg_model.module if distributed else seg_model).load_state_dict(state_dict['seg_model'], strict=True)
        (generator_D_model.module if distributed else generator_D_model).load_state_dict(state_dict['generator_model_D'], strict=True)
        (generator_A_model.module if distributed else generator_A_model).load_state_dict(state_dict['generator_model_A'], strict=True)

        optimizer_D.load_state_dict(state_dict['optimizer_D'])
        optimizer_A.load_state_dict(state_dict['optimizer_A'])
        
        if 'optimizer_seg' in state_dict:
            try:
                optimizer_seg.load_state_dict(state_dict['optimizer_seg'])
                logger.info("Successfully resumed optimizer_seg state.")
            except Exception as e:
                 logger.warning(f"Could not resume optimizer_seg state (structure might have changed due to freezing): {e}")
        else:
            logger.warning("optimizer_seg state not found in checkpoint. Initializing fresh.")
        
        if args.local_rank == 0:
            logger.info(f"from {args.resume_from} start resume training at epoch {state_epoch}")

    generator_D_model.train()
    generator_A_model.train()
    fusion_model.eval() 
    
    best_miou_D = 0.0 
    min_miou_A = 100.0 
    best_miou_AD = 0.0
    ckpt_path_D, ckpt_path_A, ckpt_path_AD = None, None, None

    if is_main_process():
        logger.info('--- Starting Training ---')
        if args.local_rank == 0:
            logger.info('starting adversarial training')

    for epoch in range(state_epoch, total_epochs + 1):
        if distributed:
            train_sampler.set_epoch(epoch)

        defender_stage_config, defender_stage_num = get_current_stage_config(epoch, cfg.training_stages)
        attacker_stage_config, attacker_stage_num = get_current_stage_config(epoch, cfg.attacker_stages)
        if is_main_process():
            logger.info(f"--- Entering Epoch {epoch}/{total_epochs} ---")
            logger.info(f"  Defender Stage {defender_stage_num}: seg_loss_weight={defender_stage_config['seg_loss_weight']}")
        
        bar_format = '{desc}[{elapsed}<{remaining},{rate_fmt}]'
        pbar = tqdm(range(niters_per_epoch), file=sys.stdout, bar_format=bar_format)
        dataloader = iter(train_loader)
        sum_losses = defaultdict(float)

        if epoch < cfg.warm_up_epoch:
            warmup_lr_D_base = cfg.optimizer_D_seg.lr * (epoch + 1) / cfg.warm_up_epoch
            optimizer_D.param_groups[0]['lr'] = warmup_lr_D_base
            warmup_lr_A = cfg.optimizer_A.lr * (epoch + 1) / cfg.warm_up_epoch
            optimizer_A.param_groups[0]['lr'] = warmup_lr_A
            warmup_lr_seg = base_lr_seg_finetune * (epoch + 1) / cfg.warm_up_epoch
            optimizer_seg.param_groups[0]['lr'] = warmup_lr_seg

        for idx in pbar:
            minibatch = next(dataloader)
            modal_x = minibatch['modal_x'].cuda(non_blocking=True)
            modal_y = minibatch['modal_y'].cuda(non_blocking=True)
            seg_label = minibatch['label'].cuda(non_blocking=True)
            img_metas = minibatch['img_metas']

            if seg_label.ndim == 3:
                seg_label = seg_label.unsqueeze(1)

            with torch.no_grad():
                fused_image = fusion_model(modal_x, modal_y)
                fused_image = clahe(fused_image)

            index_tensor, _ , _  = create_patch_index_map(
                img_height=fused_image.shape[-2], img_width=fused_image.shape[-1],
                filterSize=cfg.generator_filter_size, stride=cfg.generator_stride,
                batch_size=fused_image.shape[0], device=fused_image.device
            )
            grad_tensor =  generate_grad_box(
                model_type='res50', img_tensor= fused_image, img_height=fused_image.shape[-2],
                img_width=fused_image.shape[-1], index_tensor=index_tensor,
                filterSize=cfg.generator_filter_size, use_tk_selection=True, tk_value=cfg.tk_value)

            
            # --- step 1 ---
            set_requires_grad([generator_A_model], requires_grad=True)
            set_requires_grad([generator_D_model, seg_model], requires_grad=False)
            seg_model.eval() 
            
            _, adv_0_A, _, _, maskA = generator_A_model(modal_x, modal_y, grad=grad_tensor)
            with torch.no_grad():
                _, _, _, _, maskD_const = generator_D_model(modal_x, modal_y, grad=grad_tensor)

            enhanced_image_A = fused_image + maskA
            enhanced_image_AD_for_A = fused_image + maskA + maskD_const 

            min_l1_A, max_l1_A = cfg.attacker_l1_norm_target_range
            sparsity_loss_A = calculate_l1_range_loss(adv_0_A, min_target=min_l1_A, max_target=max_l1_A)
            quantization_loss_A = calculate_sparsity_loss(adv_0_A) 

            seg_losses_A = seg_model(img=enhanced_image_A, img_metas=img_metas, gt_semantic_seg=seg_label)
            seg_loss_A_final = sum(v for k, v in seg_losses_A.items() if 'loss' in k)
            
            seg_losses_AD_for_A = seg_model(img=enhanced_image_AD_for_A, img_metas=img_metas, gt_semantic_seg=seg_label)
            seg_loss_AD_final_for_A = sum(v for k, v in seg_losses_AD_for_A.items() if 'loss' in k)

            total_loss_A = (
                attacker_stage_config['sparsity_weight'] * sparsity_loss_A +
                attacker_stage_config['quantization_weight'] * quantization_loss_A -
                attacker_stage_config['seg_loss_weight'] * (seg_loss_A_final + 0.5 * seg_loss_AD_final_for_A)
            )

            optimizer_A.zero_grad()
            total_loss_A.backward()
            optimizer_A.step()
            
            
            # --- step 2 ---
            set_requires_grad([generator_A_model], requires_grad=False)
            set_requires_grad([generator_D_model], requires_grad=True)
            
            real_seg_model = seg_model.module if (distributed or len(cfg.gpu_ids) > 1) else seg_model
            for name, param in real_seg_model.named_parameters():
                if 'backbone' not in name:
                    param.requires_grad = True
            
            seg_model.train() 
            
            _, adv_0_D, _, _, maskD = generator_D_model(modal_x, modal_y, grad=grad_tensor)
            with torch.no_grad():
                _, _, _, _, maskA_const = generator_A_model(modal_x, modal_y, grad=grad_tensor)
            
            enhanced_image_D = fused_image + maskD
            enhanced_image_AD_for_D = fused_image + maskA_const + maskD  

            min_l1_D, max_l1_D = cfg.l1_norm_target_range
            sparsity_loss_D = calculate_l1_range_loss(adv_0_D, min_target=min_l1_D, max_target=max_l1_D)
            quantization_loss_D = calculate_sparsity_loss(adv_0_D)

            seg_losses_D = seg_model(img=enhanced_image_D, img_metas=img_metas, gt_semantic_seg=seg_label)
            seg_loss_D_final = sum(v for k, v in seg_losses_D.items() if 'loss' in k)
            
            seg_losses_AD_for_D = seg_model(img=enhanced_image_AD_for_D, img_metas=img_metas, gt_semantic_seg=seg_label)
            seg_loss_AD_final_for_D = sum(v for k, v in seg_losses_AD_for_D.items() if 'loss' in k)
            seg_losses_combined = {**seg_losses_D, **seg_losses_AD_for_D}

            total_loss_D_seg = (
                defender_stage_config['sparsity_weight'] * sparsity_loss_D +
                defender_stage_config['quantization_weight'] * quantization_loss_D +
                defender_stage_config['seg_loss_weight'] * (seg_loss_D_final + 0.5 * seg_loss_AD_final_for_D)
            )

            optimizer_D.zero_grad()
            optimizer_seg.zero_grad() 
            
            total_loss_D_seg.backward() 
            
            optimizer_D.step()
            optimizer_seg.step() 
            
            
            loss_dict = {
                'A_total_loss': total_loss_A.item(),
                'A_sparsity_loss': sparsity_loss_A.item(),
                'A_quantization_loss': quantization_loss_A.item(),
                'A_seg_loss_A': seg_loss_A_final.item(),
                'A_seg_loss_AD': seg_loss_AD_final_for_A.item(),
                
                'D_total_loss': total_loss_D_seg.item(),
                'D_sparsity_loss': sparsity_loss_D.item(),
                'D_quantization_loss': quantization_loss_D.item(),
                'D_seg_loss_D': seg_loss_D_final.item(),
                'D_seg_loss_AD': seg_loss_AD_final_for_D.item(),
            }
            for k, v in seg_losses_combined.items():
                if 'loss' in k:
                    log_key = f"D_Seg_{k.replace('_loss', '')}"
                    loss_dict[log_key] = v.item()

            lr_A = optimizer_A.param_groups[0]['lr']
            lr_D = optimizer_D.param_groups[0]['lr']
            lr_seg = optimizer_seg.param_groups[0]['lr'] 
            
            if writer:
                global_step = epoch * niters_per_epoch + idx
                for key, value in loss_dict.items():
                    tag_prefix = 'Loss_A' if key.startswith('A_') else 'Loss_D'
                    tag_name = key.replace('A_', '').replace('D_', '')
                    writer.add_scalar(f'{tag_prefix}/{tag_name}', value, global_step)
                
                writer.add_scalar('Params/lr_Attacker_A', lr_A, global_step)
                writer.add_scalar('Params/lr_Defender_D', lr_D, global_step)
                writer.add_scalar('Params/lr_SegNet_Finetune', lr_seg, global_step) 

                sum_losses["A_total_loss"] += loss_dict["A_total_loss"]
                sum_losses["D_total_loss"] += loss_dict["D_total_loss"]
                writer.add_scalar('Loss_A/avg_total_loss_epoch', sum_losses["A_total_loss"] / (idx + 1), global_step)
                writer.add_scalar('Loss_D/avg_total_loss_epoch', sum_losses["D_total_loss"] / (idx + 1), global_step)

            for key, value in loss_dict.items():
                if not key.startswith(('A_total_loss', 'D_total_loss')):
                    sum_losses[key] += value
            
            print_str = f'Epoch {epoch}/{total_epochs}' \
                    + f' Iter {idx + 1}/{niters_per_epoch}:' \
                    + f' lr_A={lr_A:.2e} |' \
                    + f' lr_D={lr_D:.2e} |' \
                    + f' lr_Seg={lr_seg:.2e} |' \
                    + f' A_loss={loss_dict["A_total_loss"]:.3f}' \
                    + f' (sp={loss_dict["A_sparsity_loss"]:.3f}, seg_A={loss_dict["A_seg_loss_A"]:.3f}, seg_AD={loss_dict["A_seg_loss_AD"]:.3f}) ||' \
                    + f' D_loss={loss_dict["D_total_loss"]:.3f}' \
                    + f' (sp={loss_dict["D_sparsity_loss"]:.3f}, seg_D={loss_dict["D_seg_loss_D"]:.3f}, seg_AD={loss_dict["D_seg_loss_AD"]:.3f})'
            pbar.set_description(print_str, refresh=False)

        if epoch >= cfg.warm_up_epoch:
            scheduler_A.step()
            scheduler_D.step() 
            scheduler_seg.step() 

        metrics = None
        
        is_val_epoch = False
        is_normal_val_epoch = (epoch > -1 and epoch % cfg.validation_interval == 0)
        is_last_epoch = (epoch == total_epochs)
        
        is_intensive_val_epoch = False
        intensive_val_cfg = cfg.get('intensive_validation')
        if intensive_val_cfg:
            start_epoch = intensive_val_cfg.get('start', float('inf'))
            end_epoch = intensive_val_cfg.get('end', float('-inf'))
            if start_epoch <= epoch <= end_epoch:
                is_intensive_val_epoch = True
                if is_main_process() and epoch == start_epoch:
                    logger.info(f"--- Entering intensive validation mode from epoch {start_epoch} to {end_epoch} ---")

        if (not args.no_validate) and (is_normal_val_epoch or is_last_epoch or is_intensive_val_epoch):
            is_val_epoch = True
            metrics = run_validation(
                seg_model=seg_model, 
                generator_A_model=generator_A_model,
                generator_D_model=generator_D_model,
                fusion_model=fusion_model,
                val_loader=val_loader, val_dataset=val_dataset, cfg=cfg, distributed=distributed,
                logger=logger, epoch=epoch, writer=writer) 
            if distributed:
                torch.distributed.barrier()

        if is_main_process():
            
            model_prefix = 'module.' if distributed or len(cfg.gpu_ids) > 1 else ''
            
            if is_val_epoch and metrics:
                current_miou_D = metrics.get('mIoU_D', 0.0)
                if current_miou_D > best_miou_D:
                    best_miou_D = current_miou_D
                    logger.info(f"🚀 [Defender] New best Defender (D) mIoU: {best_miou_D:.4f}. Saving...")
                    new_path = osp.join(cfg.work_dir, f'best_D_mIoU_epoch_{epoch}.pth')
                    torch.save({
                        'generator_model_A': (generator_A_model.module if distributed else generator_A_model).state_dict(),
                        'generator_model_D': (generator_D_model.module if distributed else generator_D_model).state_dict(),
                        'seg_model': (seg_model.module if distributed else seg_model).state_dict(),
                    }, new_path)
                    if ckpt_path_D and osp.exists(ckpt_path_D): os.remove(ckpt_path_D)
                    ckpt_path_D = new_path

                current_miou_A = metrics.get('mIoU_A', 100.0)

                logger.info(f"Checking Attacker A: mIoU={current_miou_A:.4f}")
                if current_miou_A < min_miou_A:
                    min_miou_A = current_miou_A
                    logger.info(f"  - 😈 New best Attacker (A) found! mIoU dropped to {min_miou_A:.4f}. Saving...")
                    new_path = osp.join(cfg.work_dir, f'best_A_adversarial_epoch_{epoch}.pth')
                    torch.save({
                        'generator_model_A': (generator_A_model.module if distributed else generator_A_model).state_dict(),
                        'generator_model_D': (generator_D_model.module if distributed else generator_D_model).state_dict(),
                        'seg_model': (seg_model.module if distributed else seg_model).state_dict(),
                    }, new_path)
                    if ckpt_path_A and osp.exists(ckpt_path_A): os.remove(ckpt_path_A)
                    ckpt_path_A = new_path
                else:
                    logger.info(f"  - Attack effect not better than the best ({min_miou_A:.4f}). Not saving.")

                current_miou_AD = metrics.get('mIoU_AD', 0.0)
                if current_miou_AD > best_miou_AD:
                    best_miou_AD = current_miou_AD
                    logger.info(f"🛡️ New best Robust model (AD) found! mIoU: {best_miou_AD:.4f}. Saving...")
                    new_path = osp.join(cfg.work_dir, f'best_AD_mIoU_epoch_{epoch}.pth')
                    torch.save({
                        'generator_model_A': (generator_A_model.module if distributed else generator_A_model).state_dict(),
                        'generator_model_D': (generator_D_model.module if distributed else generator_D_model).state_dict(),
                        'seg_model': (seg_model.module if distributed else seg_model).state_dict(),
                    }, new_path)
                    if ckpt_path_AD and osp.exists(ckpt_path_AD): os.remove(ckpt_path_AD)
                    ckpt_path_AD = new_path
                    
            full_checkpoint = {
                'seg_model': (seg_model.module if distributed else seg_model).state_dict(), 
                'generator_model_A': (generator_A_model.module if distributed else generator_A_model).state_dict(), 
                'generator_model_D': (generator_D_model.module if distributed else generator_D_model).state_dict(), 
                'optimizer_A': optimizer_A.state_dict(),
                'optimizer_D': optimizer_D.state_dict(), 
                'optimizer_seg': optimizer_seg.state_dict(), 
                'epoch': epoch
            }
            
            torch.save(full_checkpoint, os.path.join(cfg.work_dir, 'latest.pth'))

            if (epoch > 0 and epoch % cfg.get('checkpoint_interval', 10) == 0) or is_last_epoch:
                 torch.save(full_checkpoint, os.path.join(cfg.work_dir, f'epoch_{epoch}.pth'))
                 logger.info(f"Saved periodic checkpoint at epoch {epoch}.")

        torch.cuda.empty_cache()
        
if __name__ == '__main__':
    main()


