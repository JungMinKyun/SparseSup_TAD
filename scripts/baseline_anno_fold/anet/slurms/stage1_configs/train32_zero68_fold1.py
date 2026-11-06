annotation_path = 'src/data/annotations/activitynet-1.3/annotations/activity_net.v1-3.min.json'
block_list = 'src/data/annotations/activitynet-1.3/raw_data/Anet_videos_15fps_short256/missing_files.txt'
chunk_num = 48
class_map = 'src/data/annotations/activitynet-1.3/annotations/category_idx.txt'
data_path = 'src/datasets/ActivityNet/200'
dataset = dict(
    test=dict(
        ann_file=
        'src/data/annotations/activitynet-1.3/annotations/activity_net.v1-3.min.json',
        block_list=
        'src/data/annotations/activitynet-1.3/raw_data/Anet_videos_15fps_short256/missing_files.txt',
        class_agnostic=True,
        class_map=
        'src/data/annotations/activitynet-1.3/annotations/category_idx.txt',
        data_path='src/datasets/ActivityNet/200',
        filter_gt=False,
        pipeline=[
            dict(format='mp4', prefix='v_', type='PrepareVideoInfo'),
            dict(num_threads=4, type='mmaction.DecordInit'),
            dict(
                method='resize',
                num_clips=1,
                scale_factor=4,
                type='LoadFrames'),
            dict(type='mmaction.DecordDecode'),
            dict(scale=(
                -1,
                224,
            ), type='mmaction.Resize'),
            dict(crop_size=224, type='mmaction.CenterCrop'),
            dict(input_format='NCTHW', type='mmaction.FormatShape'),
            dict(keys=[
                'imgs',
            ], type='ConvertToTensor'),
            dict(inputs='imgs', keys=[
                'masks',
            ], type='Collect'),
        ],
        resize_length=192,
        subset_name='validation',
        test_mode=True,
        type='AnetResizeDataset'),
    train=dict(
        ann_file=
        'src/data/annotations/activitynet-1.3/annotations/activity_net.v1-3.min_train32_zero68_fold1.json',
        block_list=
        'src/data/annotations/activitynet-1.3/raw_data/Anet_videos_15fps_short256/missing_files.txt',
        class_agnostic=True,
        class_map=
        'src/data/annotations/activitynet-1.3/annotations/category_idx.txt',
        data_path='src/datasets/ActivityNet/200',
        filter_gt=True,
        pipeline=[
            dict(format='mp4', prefix='v_', type='PrepareVideoInfo'),
            dict(num_threads=4, type='mmaction.DecordInit'),
            dict(
                method='resize',
                num_clips=1,
                scale_factor=4,
                type='LoadFrames'),
            dict(type='mmaction.DecordDecode'),
            dict(scale=(
                -1,
                224,
            ), type='mmaction.Resize'),
            dict(crop_size=224, type='mmaction.CenterCrop'),
            dict(input_format='NCTHW', type='mmaction.FormatShape'),
            dict(
                keys=[
                    'imgs',
                    'gt_segments',
                    'gt_labels',
                ],
                type='ConvertToTensor'),
            dict(
                inputs='imgs',
                keys=[
                    'masks',
                    'gt_segments',
                    'gt_labels',
                ],
                type='Collect'),
        ],
        resize_length=192,
        subset_name='training',
        type='AnetResizeDataset'),
    val=dict(
        ann_file=
        'src/data/annotations/activitynet-1.3/annotations/activity_net.v1-3.min.json',
        block_list=
        'src/data/annotations/activitynet-1.3/raw_data/Anet_videos_15fps_short256/missing_files.txt',
        class_agnostic=True,
        class_map=
        'src/data/annotations/activitynet-1.3/annotations/category_idx.txt',
        data_path='src/datasets/ActivityNet/200',
        filter_gt=True,
        pipeline=[
            dict(format='mp4', prefix='v_', type='PrepareVideoInfo'),
            dict(num_threads=4, type='mmaction.DecordInit'),
            dict(
                method='resize',
                num_clips=1,
                scale_factor=4,
                type='LoadFrames'),
            dict(type='mmaction.DecordDecode'),
            dict(scale=(
                -1,
                224,
            ), type='mmaction.Resize'),
            dict(crop_size=224, type='mmaction.CenterCrop'),
            dict(input_format='NCTHW', type='mmaction.FormatShape'),
            dict(
                keys=[
                    'imgs',
                    'gt_segments',
                    'gt_labels',
                ],
                type='ConvertToTensor'),
            dict(
                inputs='imgs',
                keys=[
                    'masks',
                    'gt_segments',
                    'gt_labels',
                ],
                type='Collect'),
        ],
        resize_length=192,
        subset_name='validation',
        type='AnetResizeDataset'))
dataset_type = 'AnetResizeDataset'
evaluation = dict(
    blocked_videos=
    'src/data/annotations/activitynet-1.3/annotations/blocked.json',
    ground_truth_filename=
    'src/data/annotations/activitynet-1.3/annotations/activity_net.v1-3.min.json',
    subset='validation',
    tiou_thresholds=[
        0.5,
        0.55,
        0.6,
        0.65,
        0.7,
        0.75,
        0.8,
        0.85,
        0.9,
        0.95,
    ],
    type='mAP')
gt_json_path = 'src/data/annotations/activitynet-1.3/annotations/activity_net.v1-3.min.json'
inference = dict(load_from_raw_predictions=False, save_raw_prediction=False)
model = dict(
    backbone=dict(
        backbone=dict(
            depth=24,
            embed_dims=1024,
            img_size=224,
            mlp_ratio=4,
            norm_cfg=dict(eps=1e-06, type='LN'),
            num_frames=16,
            num_heads=16,
            patch_size=16,
            qkv_bias=True,
            return_feat_map=True,
            type='VisionTransformerCP',
            with_cp=False),
        custom=dict(
            freeze_backbone=True,
            norm_eval=True,
            post_processing_pipeline=[
                dict(
                    keys=[
                        'feats',
                    ],
                    ops='b n c t h w -> b c t',
                    reduction='mean',
                    type='Reduce'),
                dict(
                    keys=[
                        'feats',
                    ],
                    ops='(b t1) c t -> b c (t1 t)',
                    t1=48,
                    type='Rearrange'),
                dict(keys=[
                    'feats',
                ], size=192, type='Interpolate'),
            ],
            pre_processing_pipeline=[
                dict(
                    keys=[
                        'frames',
                    ],
                    ops='b n c (t1 t) h w -> (b t1) n c t h w',
                    t1=48,
                    type='Rearrange'),
            ],
            pretrain=
            'pretrained/vit-large-p16_videomae-k400-pre_16x4x1_kinetics-400_20221013-229dbb03.pth'
        ),
        data_preprocessor=dict(
            format_shape='NCTHW',
            mean=[
                123.675,
                116.28,
                103.53,
            ],
            std=[
                58.395,
                57.12,
                57.375,
            ],
            type='mmaction.ActionDataPreprocessor'),
        type='mmaction.Recognizer3D'),
    neck=dict(
        in_channels=256, num_levels=6, out_channels=256, type='FPNIdentity'),
    projection=dict(
        arch=(
            2,
            2,
            5,
        ),
        attn_cfg=dict(n_head=4, n_mha_win_size=-1),
        conv_cfg=dict(kernel_size=3, proj_pdrop=0.0),
        in_channels=1024,
        input_pdrop=0.2,
        max_seq_len=192,
        norm_cfg=dict(type='LN'),
        out_channels=256,
        path_pdrop=0.1,
        type='Conv1DTransformerProj',
        use_abs_pe=True),
    rpn_head=dict(
        center_sample='radius',
        center_sample_radius=1.5,
        cls_prior_prob=0.01,
        feat_channels=256,
        in_channels=256,
        label_smoothing=0.1,
        loss=dict(
            cls_loss=dict(type='FocalLoss'), reg_loss=dict(type='DIOULoss')),
        loss_normalizer=200,
        loss_normalizer_momentum=0.9,
        loss_weight=2.0,
        num_classes=1,
        num_convs=2,
        prior_generator=dict(
            regression_range=[
                (
                    0,
                    4,
                ),
                (
                    4,
                    8,
                ),
                (
                    8,
                    16,
                ),
                (
                    16,
                    32,
                ),
                (
                    32,
                    64,
                ),
                (
                    64,
                    10000,
                ),
            ],
            strides=[
                1,
                2,
                4,
                8,
                16,
                32,
            ],
            type='PointGenerator'),
        type='ActionFormerHead'),
    type='ActionFormer')
optimizer = dict(lr=0.001, paramwise=True, type='AdamW', weight_decay=0.05)
post_processing = dict(
    external_cls=dict(
        path=
        'src/data/annotations/activitynet-1.3/classifiers/cuhk_val_simp_7.json',
        topk=2,
        type='CUHKANETClassifier'),
    nms=dict(
        max_seg_num=100,
        min_score=0.001,
        multiclass=False,
        sigma=0.7,
        use_soft_nms=True,
        voting_thresh=0.9),
    save_dict=True)
resize_length = 192
scale_factor = 4
scheduler = dict(
    max_epoch=15, type='LinearWarmupCosineAnnealingLR', warmup_epoch=5)
solver = dict(
    amp=True,
    clip_grad_norm=1,
    ema=True,
    fp16_compress=True,
    test=dict(batch_size=32, num_workers=8),
    train=dict(batch_size=32, num_workers=8),
    val=dict(batch_size=32, num_workers=8))
work_dir = 'exp/anet/adatad/gt_only/gt_only_frozen_train32_zero68_fold1_seed42/20261105_102203_3392928'
workflow = dict(
    checkpoint_interval=10,
    end_epoch=15,
    logging_interval=200,
    val_eval_interval=5,
    val_loss_interval=-1,
    val_start_epoch=9)
