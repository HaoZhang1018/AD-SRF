import torch
import torch.nn as nn

from .model import GeneratorResnet



class GeneratorResnetWrapper(nn.Module):

    def __init__(self, inception=False, eps=1.0, evaluate=False):
        super(GeneratorResnetWrapper, self).__init__()
        self.generator = GeneratorResnet(inception=inception, eps=eps, evaluate=evaluate)

    def forward(self, x, y, grad):

        if x.shape[1] != 3 or y.shape[1] != 3:
            raise ValueError("Two input tensors must have 3 channels (RGB).")

        input_tensor = torch.cat((x, y), dim=1)

        return self.generator(input_tensor, grad)




