import torch
import numpy as np
import torchvision
import torchvision.transforms as transforms


def grad_topk(grad, index, filterSize, Tk):

    B, _, H, W = grad.shape
    num_patches = index.shape[1]
    box_size = filterSize * filterSize

    grad_flat = grad.view(B, H * W)
    tmp = grad_flat.gather(dim=1, index=index.view(B, -1)).view(index.shape)
    norm_tmp = torch.norm(tmp, dim=-1)

    k = int(num_patches * Tk)
    _, top_indices = torch.topk(norm_tmp, k=k, dim=-1)

    mask = torch.zeros_like(norm_tmp)
    mask.scatter_(dim=1, index=top_indices, value=1.0)
    
    mask_expanded = mask.repeat_interleave(box_size, dim=1)
    
    grad_out_flat = torch.zeros_like(grad_flat)
    grad_out_flat.scatter_(dim=1, index=index.view(B, -1), src=mask_expanded)
    
    return grad_out_flat.view(grad.shape)


def grad_choose(grad, index, filterSize, choose):

    box_size = filterSize * filterSize
    for i in range(len(grad)):

        tmp = torch.take(grad[i], index[i])
        norm_tmp = torch.norm(tmp, dim=-1)
        norm_UD = torch.argsort(norm_tmp, descending=True)
        norm_len = len(norm_tmp)
        choose_ch = [int(norm_len*choose[0]), int(norm_len*choose[1])]
        choose_index = norm_UD[choose_ch[0]:choose_ch[1]]
        norm_0 = torch.zeros_like(norm_tmp).detach().to(grad.device)
        norm_0[choose_index] = 1
        norm_tmp_k = norm_0
        tmp_bi = torch.as_tensor(norm_tmp_k.repeat_interleave(box_size)) * 1.0
        grad[i] = grad[i].put_(index[i], tmp_bi)
    return grad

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


def generate_grad_box(
    model_type,
    img_tensor,
    img_height,
    img_width,
    index_tensor,
    filterSize,
    use_tk_selection,
    tk_value=0.6,
    choose_values=[0.0, 0.5]
):

    device = img_tensor.device
    back_fea = torch.tensor([]).to(device)
    back_grad = torch.tensor([]).to(device)

    def backward_hook(module, grad_in, grad_out):
        nonlocal back_grad
        back_grad = grad_out[0].clone().detach()

    def forward_hook(module, input, output):
        nonlocal back_fea
        back_fea = output.detach()

    hook_handle_fwd = None
    hook_handle_bwd = None
    if model_type == 'res50':
        model = torchvision.models.resnet50(pretrained=True)
        target_layer = model.layer4[-1]
        hook_handle_fwd = target_layer.register_forward_hook(forward_hook)
        hook_handle_bwd = target_layer.register_full_backward_hook(backward_hook)
    elif model_type == 'incv3':
        model = torchvision.models.inception_v3(pretrained=True)
        target_layer = model.Mixed_7c
        hook_handle_fwd = target_layer.register_forward_hook(forward_hook)
        hook_handle_bwd = target_layer.register_full_backward_hook(backward_hook)
    else:
        raise ValueError("Not supported model type: {}".format(model_type))

    model.eval()
    model.to(device)

    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]
    
    img_in = img_tensor.clone().detach()
    for c in range(3):
        img_in[:, c, :, :] = (img_in[:, c, :, :] - mean[c]) / std[c]
    
    out = model(img_in)
    out.backward(torch.ones_like(out))
    
    if hook_handle_fwd:
        hook_handle_fwd.remove()
    if hook_handle_bwd:
        hook_handle_bwd.remove()

    grad = back_grad.mean(dim=-1, keepdim=True).mean(dim=-2, keepdim=True)
    grad_fea = (grad * back_fea).sum(dim=1)
    resize = transforms.Resize((img_height, img_width))
    G_F = resize(grad_fea).reshape(len(img_tensor), 1, img_height, img_width)

    if use_tk_selection:
        grad_box = grad_topk(G_F, index_tensor, filterSize, tk_value)
    else:
        grad_box = grad_choose(G_F, index_tensor, filterSize, choose_values)
        
    return grad_box



