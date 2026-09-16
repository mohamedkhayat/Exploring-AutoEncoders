import torchvision.transforms.v2 as transforms


def get_transforms(
    img_size: int, in_channels: int, mean=None, std=None
) -> transforms.Compose:
    """
    Build the transform pipeline for a given dataset config.

        Args:
        img_size:    Target spatial size (H = W). Must be divisible by
                     2^num_encoder_blocks (e.g. 32 for 3 blocks).
        in_channels: 1 for grayscale, 3 for RGB.
        mean, std:   Per-channel normalization stats (measure once on the
                     train split, e.g. mean=[0.2856], std=[0.3385] for
                     FashionMNIST through this pipeline). If omitted, no
                     Normalize step is added.

    Returns:
        A composed transform pipeline.
    """
    pipeline = []

    if in_channels == 1:
        pipeline.append(transforms.Grayscale(num_output_channels=1))
    else:
        pipeline.append(transforms.Grayscale(num_output_channels=3))

    # maybe add padding / resize to nearest multiple of 2 ?
    pipeline.append(transforms.Resize((img_size, img_size)))

    pipeline.append(transforms.ToTensor())

    if mean is not None and std is not None:
        pipeline.append(transforms.Normalize(mean=mean, std=std))

    return transforms.Compose(pipeline)
