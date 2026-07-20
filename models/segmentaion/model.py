import os
import sys

import torch
import torch.nn as nn

from mmseg.models import build_segmentor

class SegNet(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        
        self.model = build_segmentor(
            cfg.model,
            train_cfg=cfg.get('train_cfg'),
            test_cfg=cfg.get('test_cfg'))
        
    def forward(self, img, img_meta, rescale=True):
        seg_pred = self.model.inference(img, img_meta, rescale)
        return seg_pred