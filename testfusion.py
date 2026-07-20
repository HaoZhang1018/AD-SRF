import argparse
import os
import torch
import torch.nn.functional as F
from tqdm import tqdm
import cv2
import numpy as np
from mmcv.utils import Config
from collections import OrderedDict
from datasets import FusionDataset
from utils.tools import decode_tensor_to_image


def parse_args():
    parser = argparse.ArgumentParser(description='Test FusionNet')
    parser.add_argument('config', help='train config file path')
    parser.add_argument('--data-dir', default="/path/to/your/test_data", help='test data root')
    parser.add_argument('--modal-x', default="visible", help='modal x folder')
    parser.add_argument('--modal-y', default="infrared", help='modal y folder')
    parser.add_argument('--load-from', default="/path/to/your/fusion_ckpt.pth", help='checkpoint path')
    parser.add_argument('--save-dir', default="/path/to/your/save_dir", help='save path')
    args = parser.parse_args()
    return args


def main():
    args = parse_args()
    cfg = Config.fromfile(args.config)

    if args.load_from is not None: cfg.load_from = args.load_from
    if args.save_dir is not None: cfg.save_dir = args.save_dir
    os.makedirs(cfg.save_dir, exist_ok=True)
    cfg.device = 'cuda:3'
    
    
    # MODEL_H, MODEL_W = 480, 640  # 480,640 for MFNet
    MODEL_H, MODEL_W = 600, 800  # 600,800 for FMB

    from models import FusionNet
    model = FusionNet(cfg.img_size, cfg.model)

    if args.load_from is not None:
        state_dict = torch.load(args.load_from, map_location='cpu')
        weights = state_dict['model'] if 'model' in state_dict else state_dict
        new_weights = OrderedDict()
        for k, v in weights.items():
            name = k[7:] if k.startswith('module.') else k
            new_weights[name] = v
        model.load_state_dict(new_weights, strict=True)

    test_dataset = FusionDataset(args.data_dir, args.modal_x, args.modal_y)
    print(f"Load {len(test_dataset)} files.")

    model.to(cfg.device)
    model.eval()

    with torch.no_grad():
        for idx in tqdm(range(len(test_dataset))):
            modal_x, modal_y, image_size, filename = test_dataset[idx]
            if len(modal_x.shape) == 4:
                modal_x = modal_x.squeeze(0)
            if len(modal_y.shape) == 4:
                modal_y = modal_y.squeeze(0)
            c, h, w = modal_x.shape
            
            is_large_image = (h > MODEL_H) or (w > MODEL_W)

            if is_large_image:
                input_x = F.interpolate(modal_x.unsqueeze(0), size=(MODEL_H, MODEL_W), mode='bilinear', align_corners=False).squeeze(0)
                input_y = F.interpolate(modal_y.unsqueeze(0), size=(MODEL_H, MODEL_W), mode='bilinear', align_corners=False).squeeze(0)
            else:
                diff_h = MODEL_H - h
                diff_w = MODEL_W - w
                input_x = F.pad(modal_x.unsqueeze(0), (0, diff_w, 0, diff_h), mode='reflect').squeeze(0)
                input_y = F.pad(modal_y.unsqueeze(0), (0, diff_w, 0, diff_h), mode='reflect').squeeze(0)
            
            input_x_batch = input_x.unsqueeze(0)
            input_y_batch = input_y.unsqueeze(0)
            
            input_x_batch = input_x_batch.to(cfg.device)
            input_y_batch = input_y_batch.to(cfg.device)

            out = model(input_x_batch, input_y_batch)
            out_bgr = decode_tensor_to_image(out)

            if is_large_image:
                final_img = cv2.resize(out_bgr, (w, h), interpolation=cv2.INTER_CUBIC)
            else:
                final_img = out_bgr[:h, :w, :]
            cv2.imwrite(os.path.join(cfg.save_dir, f"{filename}.png"), final_img)

if __name__ == '__main__':
    main()