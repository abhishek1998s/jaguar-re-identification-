"""Train/val/TTA augmentation pipelines using albumentations."""

import albumentations as A
from albumentations.pytorch import ToTensorV2

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def get_train_transforms(img_size=384):
    return A.Compose([
        A.LongestMaxSize(max_size=int(img_size * 1.15)),  # ~440 for 384
        A.PadIfNeeded(
            min_height=img_size, min_width=img_size,
            border_mode=0, fill=0,
        ),
        A.RandomCrop(height=img_size, width=img_size, p=1.0),
        A.HorizontalFlip(p=0.5),
        A.Affine(
            translate_percent=(-0.05, 0.05), scale=(0.9, 1.1), rotate=(-15, 15),
            border_mode=0, p=0.5,
        ),
        A.ColorJitter(
            brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05, p=0.5
        ),
        A.CoarseDropout(
            num_holes_range=(1, 4),
            hole_height_range=(int(img_size * 0.05), int(img_size * 0.1)),
            hole_width_range=(int(img_size * 0.05), int(img_size * 0.1)),
            fill=0, p=0.3,
        ),
        A.GaussianBlur(blur_limit=(3, 5), p=0.2),
        A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ToTensorV2(),
    ])


def get_val_transforms(img_size=384):
    return A.Compose([
        A.LongestMaxSize(max_size=img_size),
        A.PadIfNeeded(
            min_height=img_size, min_width=img_size,
            border_mode=0, fill=0,
        ),
        A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ToTensorV2(),
    ])


def get_tta_transforms(img_size=384, tta_scales=None):
    """Return a list of transform pipelines for TTA."""
    if tta_scales is None:
        tta_scales = [350, 440]

    transforms_list = []

    # Original (no flip)
    transforms_list.append(get_val_transforms(img_size))

    # Horizontal flip
    transforms_list.append(A.Compose([
        A.LongestMaxSize(max_size=img_size),
        A.PadIfNeeded(
            min_height=img_size, min_width=img_size,
            border_mode=0, fill=0,
        ),
        A.HorizontalFlip(p=1.0),
        A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ToTensorV2(),
    ]))

    # Multi-scale
    for scale in tta_scales:
        transforms_list.append(A.Compose([
            A.LongestMaxSize(max_size=scale),
            A.PadIfNeeded(
                min_height=img_size, min_width=img_size,
                border_mode=0, fill=0,
            ),
            A.CenterCrop(height=img_size, width=img_size),
            A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ToTensorV2(),
        ]))

    return transforms_list
