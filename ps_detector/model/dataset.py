# ps_detector/model/dataset.py
import os
import torch
import pandas as pd
import numpy as np
from PIL import Image as PilImage
from torch.utils.data import Dataset
from tqdm import tqdm
import torchvision.transforms.functional as TF

from .. import config
from ..features.extraction import (
    handle_exif_orientation, get_ela_map, get_noise_map_gpu,
    get_highpass_map_gpu, get_dct_map_gpu, get_texture_map_gpu, try_close
)


class PSImagePatchDataset(Dataset):
    """
    PyTorch Dataset for loading image patches and their corresponding feature maps.
    """

    def __init__(self, df, device, is_train=True):
        self.df = df.reset_index(drop=True)
        self.device = device
        self.is_train = is_train
        self.patch_map = []
        self._create_patch_map()

    def _create_patch_map(self):
        print(f"Creating patch map for {'training' if self.is_train else 'validation'} set...")
        for df_idx, row in tqdm(self.df.iterrows(), total=len(self.df)):
            img_path = str(row[config.COL_IMAGE_PATH])
            abs_img_path = os.path.normpath(os.path.join(config.PROJECT_ROOT, img_path))

            if not os.path.exists(abs_img_path):
                continue

            try:
                with PilImage.open(abs_img_path) as img:
                    img_w, img_h = img.size

                num_patches = 0
                for y in range(0, img_h - config.PATCH_HEIGHT + 1, config.PATCH_HEIGHT):
                    for x in range(0, img_w - config.PATCH_WIDTH + 1, config.PATCH_WIDTH):
                        self.patch_map.append((df_idx, x, y))
                        num_patches += 1

                if num_patches == 0:
                    # Handle images smaller than a patch if necessary
                    pass

            except Exception as e:
                print(f"Warning: Could not read image size for {abs_img_path}. Skipping. Error: {e}")

    def __len__(self):
        return len(self.patch_map)

    def __getitem__(self, idx):
        df_idx, patch_x, patch_y = self.patch_map[idx]

        row = self.df.iloc[df_idx]
        img_path = os.path.normpath(os.path.join(config.PROJECT_ROOT, str(row[config.COL_IMAGE_PATH])))
        label = torch.tensor(float(row[config.COL_LABEL]), dtype=torch.float32)

        pil_oriented = None
        try:
            with PilImage.open(img_path) as pil_img:
                pil_rgb = pil_img.convert('RGB')
            pil_oriented = handle_exif_orientation(pil_rgb)

            # Crop the patch area from the full image before generating features
            patch_pil = pil_oriented.crop(
                (patch_x, patch_y, patch_x + config.PATCH_WIDTH, patch_y + config.PATCH_HEIGHT))

            # Generate features for the patch
            inputs_for_model = []

            if config.USE_RGB_STREAM:
                rgb_tensor = TF.to_tensor(patch_pil).to(self.device)
                inputs_for_model.append(rgb_tensor)

            if config.USE_ELA_STREAM:
                ela_map = get_ela_map(patch_pil, quality=config.ELA_QUALITY)
                ela_tensor = TF.to_tensor(ela_map).to(self.device)
                inputs_for_model.append(ela_tensor)
                try_close(ela_map)

            # For GPU-based features, we need the RGB tensor of the patch
            if any([config.USE_NOISE_STREAM, config.USE_HIGHPASS_STREAM, config.USE_DCT_STREAM,
                    config.USE_TEXTURE_STREAM]):
                rgb_tensor_for_features = TF.to_tensor(patch_pil).to(self.device)
                if config.USE_NOISE_STREAM:
                    inputs_for_model.append(get_noise_map_gpu(rgb_tensor_for_features))
                if config.USE_HIGHPASS_STREAM:
                    inputs_for_model.append(get_highpass_map_gpu(rgb_tensor_for_features))
                if config.USE_DCT_STREAM:
                    inputs_for_model.append(get_dct_map_gpu(rgb_tensor_for_features))
                if config.USE_TEXTURE_STREAM:
                    inputs_for_model.append(get_texture_map_gpu(rgb_tensor_for_features))

            return tuple(inputs_for_model), label.unsqueeze(0)

        except Exception as e:
            print(f"Error loading patch from {img_path} at ({patch_x}, {patch_y}): {e}")
            # Return a dummy patch and label on error
            dummy_inputs = []
            if config.USE_RGB_STREAM: dummy_inputs.append(
                torch.zeros((config.CHANNELS_RGB, config.PATCH_HEIGHT, config.PATCH_WIDTH), device=self.device))
            if config.USE_ELA_STREAM: dummy_inputs.append(
                torch.zeros((config.CHANNELS_ELA, config.PATCH_HEIGHT, config.PATCH_WIDTH), device=self.device))
            # ... add for other streams
            return tuple(dummy_inputs), torch.tensor([0.0], dtype=torch.float32)
        finally:
            try_close(pil_oriented)
