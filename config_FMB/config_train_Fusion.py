# yapf:disable
log_config = dict(
    interval=50,
    hooks=[
        dict(type='TextLoggerHook', by_epoch=False),
        # dict(type='TensorboardLoggerHook')
    ])
# yapf:enable
dist_params = dict(backend='nccl')
log_level = 'INFO'
load_from = None
resume_from = None
workflow = [('train', 1)]
cudnn_benchmark = True


img_size = (600, 800)
model = "SwinViTLight"
work_dir = './work_dirs_FMB/train_Fusion' 
# dataset settings
datasets = dict(dataset_name="FMBEnhance",  
                image_height=600, 
                image_width=800,
                root="/path/to/your/dataset/FMB/", 
                path1="visible", 
                path1_HQ="visible_HQ", 
                path1_suffix=".png",
                path2="infrared", 
                path2_HQ="infrared_HQ", 
                path2_suffix=".png",
                label="label", 
                label_suffix=".png", 
                split=None, 
                ignore_index=255,
                class_names=[
                    'background', 'Road', 'Sidewalk', 'Building', 'Lamp', 'Sign', 
                    'Vegetation', 'Sky', 'Person', 'Car', 'Truck', 'Bus', 
                    'Motorcycle', 'Bicycle', 'Pole'
                ])

# optimizer
optimizer = dict(type='AdamW', lr=6e-5, betas=(0.9, 0.999), weight_decay=0.01,
                 paramwise_cfg=dict(custom_keys={'absolute_pos_embed': dict(decay_mult=0.),
                                                 'relative_position_bias_table': dict(decay_mult=0.),
                                                 'norm': dict(decay_mult=0.)}))
# lr config
lr_power=1.0
nepochs=200
warm_up_epoch=10

# train config
train = dict(train_scale_array=[0.5, 0.75, 1, 1.25, 1.5, 1.75], 
             batch_size=1, num_workers=4,
             Mask=dict(size=40, strategy="none"))

# checkpoint
checkpoint = dict(start_epoch=1, step=5)

# loss config
loss = dict(weight=[0.5, 2, 2], method="FMB") 

# place holder for new verison mmseg compatiability
resume_from = None
device = 'cuda'