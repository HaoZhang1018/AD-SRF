import numpy as np
import torch
import cv2

def calculate_sparsity_loss(adv_0):
    return torch.norm(adv_0, 1)

def calculate_l1_range_loss(adv_0, min_target, max_target):
    l1_norm = torch.norm(adv_0, p=1)
    loss_low = torch.relu(min_target - l1_norm)
    loss_high = torch.relu(l1_norm - max_target)

    total_range_loss = loss_low + loss_high
    
    return total_range_loss

def calculate_quantization_loss(adv_00, grad_box):
    bi_adv_00 = torch.where(adv_00 < 0.5, torch.zeros_like(adv_00), torch.ones_like(adv_00) * grad_box)
    
    loss = torch.sum((bi_adv_00 - adv_00) ** 2)
    return loss

def clahe(tensor_batch):
    tensor_batch = torch.clamp(tensor_batch, 0.0, 1.0)
    clahe_obj = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced_batch = []
    for img_tensor in tensor_batch:
        img_np_rgb = (img_tensor.cpu().numpy().transpose(1, 2, 0) * 255.0).astype(np.uint8)
        if len(img_np_rgb.shape) == 2 or img_np_rgb.shape[2] == 1:
            if len(img_np_rgb.shape) == 3:
                img_np_rgb = img_np_rgb.squeeze(axis=2)
            enhanced_img = clahe_obj.apply(img_np_rgb)
            enhanced_rgb = cv2.cvtColor(enhanced_img, cv2.COLOR_GRAY2RGB)
        else:
            lab = cv2.cvtColor(img_np_rgb, cv2.COLOR_RGB2LAB)
            l, a, b = cv2.split(lab)
            enhanced_l = clahe_obj.apply(l)
            merged_lab = cv2.merge((enhanced_l, a, b))
            enhanced_rgb = cv2.cvtColor(merged_lab, cv2.COLOR_LAB2RGB)
        enhanced_tensor = torch.from_numpy(enhanced_rgb.astype(np.float32) / 255.0).permute(2, 0, 1)
        enhanced_batch.append(enhanced_tensor)
    return torch.stack(enhanced_batch).to(tensor_batch.device)

def grad_topk(grad, index, filterSize, Tk, img_height, img_width, device):

    num_patches = (img_width // filterSize) * (img_height // filterSize)
    k = int(num_patches * Tk)
    box_size = filterSize * filterSize
    for i in range(len(grad)):
        tmp = torch.take(grad[i], index[i])
        norm_tmp = torch.norm(tmp, dim=-1)
        g_topk = torch.topk(norm_tmp, k=k, dim=-1)
        top = g_topk.values.max() + 1
        norm_tmp_k = norm_tmp.put_(g_topk.indices, torch.FloatTensor([top] * k).to(device))
        norm_tmp_k = torch.where(norm_tmp_k == top, 1., 0.)
        tmp_bi = torch.as_tensor(norm_tmp_k.repeat_interleave(box_size)) * 1.0
        grad[i] = grad[i].put_(index[i], tmp_bi)
    return grad

def grad_choose(grad, index, filterSize, choose, img_height, img_width, device):
    box_size = filterSize * filterSize
    for i in range(len(grad)):
        tmp = torch.take(grad[i], index[i])
        norm_tmp = torch.norm(tmp, dim=-1)
        norm_UD = torch.argsort(norm_tmp,descending=True)
        norm_len = len(norm_tmp)
        choose_ch = [int(norm_len*choose[0]),int(norm_len*choose[1])]
        choose_index = norm_UD[choose_ch[0]:choose_ch[1]]
        norm_0 = torch.zeros_like(norm_tmp).detach().to(device)
        norm_0[choose_index] = 1
        norm_tmp_k = norm_0
        tmp_bi = torch.as_tensor(norm_tmp_k.repeat_interleave(box_size)) * 1.0
        grad[i] = grad[i].put_(index[i], tmp_bi)
    return grad

def decode_tensor_to_image(tensor_output):
    tensor = clahe(tensor_output) 
    out_tensor = tensor[0]
    out_np_rgb = (out_tensor.cpu().numpy().transpose([1, 2, 0]) * 255.0).astype(np.uint8)
    out_bgr = cv2.cvtColor(out_np_rgb, cv2.COLOR_RGB2BGR)
    return out_bgr

def generate_structured_mask(G_F, index, filterSize, use_topk, tk_value, choose_range, img_height, img_width, device):

    if use_topk:
        grad_box = grad_topk(G_F, index, filterSize, tk_value, img_height, img_width, device)
    else:
        grad_box = grad_choose(G_F, index, filterSize, choose_range, img_height, img_width, device)
    return grad_box


def create_patch_index_map(img_height, img_width, filterSize, stride, batch_size, device):

    P = int(np.floor((img_width - filterSize) / stride) + 1)
    Q = int(np.floor((img_height - filterSize) / stride) + 1)
    
    num_patches = P * Q
    index = np.ones([num_patches, filterSize * filterSize], dtype=int)
    
    tmpidx = 0
    for q in range(Q):
        plus1 = q * stride * img_width 
        for p in range(P):
            plus2 = p * stride
            index_ = np.array([], dtype=int)
            for i in range(filterSize):
                plus = i * img_width + plus1 + plus2 
                index_ = np.append(index_, np.arange(plus, plus + filterSize, dtype=int))
            index[tmpidx] = index_
            tmpidx += 1
            
    index_tensor = torch.LongTensor(np.tile(index, (batch_size, 1, 1))).to(device)
    
    return index_tensor, P, Q


