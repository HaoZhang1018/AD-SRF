log_config = dict(
    interval=50, hooks=[dict(type='TextLoggerHook', by_epoch=False)])
dist_params = dict(backend='nccl')
log_level = 'INFO'
load_from = None
resume_from = None
cudnn_benchmark = True
img_size = (600, 800)
default_scope = 'mmseg'
env_cfg = dict(
    cudnn_benchmark=True,
    mp_cfg=dict(mp_start_method='fork', opencv_num_threads=0),
    dist_cfg=dict(backend='nccl'))
vis_backends = [dict(type='LocalVisBackend')]
visualizer = dict(
    type='SegLocalVisualizer',
    vis_backends=[dict(type='LocalVisBackend')],
    name='visualizer')
find_unused_parameters = True 
work_dir = '/path/to/your/work_dir' 
device = 'cuda'

fusion_model = 'SwinViTLight'
fusion_ckpt_path = '/path/to/your/fusion_ckpt.pth'

seg_model = dict(
    type='EncoderDecoder',
    pretrained=None,
    backbone=dict(type='overlock_b', pretrained=False, drop_path_rate=0.5),
    decode_head=dict(
        type='UPerHead',
        in_channels=[80, 160, 528, 720],
        in_index=[0, 1, 2, 3],
        pool_scales=(1, 2, 3, 6),
        channels=512,
        dropout_ratio=0.1,
        num_classes=15,
        norm_cfg=dict(type='SyncBN', requires_grad=True),
        align_corners=False,
        loss_decode=dict(
            type='CrossEntropyLoss', use_sigmoid=False, loss_weight=1.0)),
    auxiliary_head=dict(
        type='FCNHead',
        in_channels=528,
        in_index=2,
        channels=256,
        num_convs=1,
        concat_input=False,
        dropout_ratio=0.1,
        num_classes=15,
        norm_cfg=dict(type='SyncBN', requires_grad=True),
        align_corners=False,
        loss_decode=dict(
            type='CrossEntropyLoss', use_sigmoid=False, loss_weight=0.4)),
    train_cfg=dict(),
    test_cfg=dict(mode='whole'))

seg_ckpt_path = '/path/to/your/pretrained_seg_ckpt.pth'

#  --- resume training (optional) ---
generator_D_ckpt_path = None 
generator_A_ckpt_path = None

datasets = dict(
    dataset_name='FMBEnhance',
    image_height=600,
    image_width=800,
    root='/path/to/your/dataset/FMB/',
    path1='visible',
    path1_HQ='visible_HQ',
    path1_suffix='.png',
    path2='infrared',
    path2_HQ='infrared_HQ',
    path2_suffix='.png',
    label='label',
    label_suffix='.png',
    split=None,
    ignore_index=255,
    class_names=[
        'background', 'Road', 'Sidewalk', 'Building', 'Lamp', 'Sign', 
        'Vegetation', 'Sky', 'Person', 'Car', 'Truck', 'Bus', 
        'Motorcycle', 'Bicycle', 'Pole'
    ])
num_classes = 15

train = dict(
    train_scale_array=[0.5, 0.75, 1, 1.25, 1.5, 1.75],
    batch_size=1,
    num_workers=1,
    Mask=dict(size=40, strategy='none'))
gpu_ids = range(0, 4)

# --- optimizer ---
optimizer_D_seg = dict(
    type='AdamW',
    lr=6e-05,
    betas=(0.9, 0.999),
    weight_decay=0.01)

optimizer_A = dict(
    type='AdamW',
    lr=6e-05,  
    betas=(0.9, 0.999),
    weight_decay=0.01)

# --- hyp ---
total_epochs = 200
warm_up_epoch = 10

lr_scheduler_D_seg = dict(type='CosineAnnealingLR',T_max=200, eta_min=1e-07)
lr_scheduler_A = dict(type='CosineAnnealingLR', T_max=200,eta_min=1e-07)
seg_finetune_lr_scale = 0.01
# --- generator ---
generator_filter_size = 20 # no use
generator_stride = 20 # no use
tk_value = 0.6 # no use
generator_D_eps = 0.0078
generator_A_eps = 0.0078  
l1_norm_target_range = [12000, 16000] # D
attacker_l1_norm_target_range = [12000, 16000] # A

# weight for different loss components, quantization_weight no use, just record
training_stages = [
    dict(epochs=10, seg_loss_weight=1, sparsity_weight=5e-05, quantization_weight=0),
    dict(epochs=190, seg_loss_weight=1, sparsity_weight=1e-04, quantization_weight=0)
]
attacker_stages = [
    dict(epochs=10, seg_loss_weight=1, sparsity_weight=1e-04, quantization_weight=0),
    dict(epochs=190, seg_loss_weight=1, sparsity_weight=5e-04, quantization_weight=0)
]

validation_interval = 1 # val freq
checkpoint_interval = 5 # save freq
