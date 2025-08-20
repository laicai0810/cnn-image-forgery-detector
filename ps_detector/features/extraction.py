# ps_detector/features/extraction.py
import cv2
import numpy as np
import os
import threading
import torch
import traceback
from PIL import Image as PilImage, ImageChops, ExifTags
from skimage.feature import local_binary_pattern as skimage_lbp
import torchvision.transforms.functional as TF
import torch.nn.functional as F_torch

from .. import config


def try_close(obj):
    """Safely close an object if it has a 'close' method."""
    if obj and hasattr(obj, 'close'):
        try:
            obj.close()
        except Exception:
            pass


def handle_exif_orientation(pil_image):
    """Corrects image orientation based on EXIF data."""
    try:
        exif = pil_image._getexif()
        if exif is not None:
            orientation_tag = next((tag for tag, name in ExifTags.TAGS.items() if name == 'Orientation'), None)
            if orientation_tag and orientation_tag in exif:
                orientation = exif[orientation_tag]
                if orientation == 3:
                    pil_image = pil_image.rotate(180, expand=True)
                elif orientation == 6:
                    pil_image = pil_image.rotate(270, expand=True)
                elif orientation == 8:
                    pil_image = pil_image.rotate(90, expand=True)
    except (AttributeError, KeyError, IndexError, TypeError, OSError):
        pass
    return pil_image


def get_ela_map(pil_image_oriented, quality=config.ELA_QUALITY, target_size_pil=None):
    """Generates an Error Level Analysis (ELA) map for an image."""
    temp_file_ela = f"temp_ela_{os.getpid()}_{threading.get_ident()}.jpg"
    ela_pil_gray = None
    try:
        pil_image_oriented.save(temp_file_ela, "JPEG", quality=quality)
        with PilImage.open(temp_file_ela) as resaved_pil_obj:
            if pil_image_oriented.mode != resaved_pil_obj.mode:
                resaved_pil_obj = resaved_pil_obj.convert(pil_image_oriented.mode)
            ela_image_pil_obj = ImageChops.difference(pil_image_oriented, resaved_pil_obj)

        with ela_image_pil_obj:
            ela_pil_gray_temp = ela_image_pil_obj.convert('L')

        if target_size_pil:
            ela_pil_gray = ela_pil_gray_temp.resize(target_size_pil, PilImage.Resampling.LANCZOS)
            try_close(ela_pil_gray_temp)
        else:
            ela_pil_gray = ela_pil_gray_temp

    except Exception as e:
        print(f"    [Feature Extraction] ELA map generation failed: {e}")
        size = target_size_pil or pil_image_oriented.size
        ela_pil_gray = PilImage.new('L', size, color=0)
    finally:
        if os.path.exists(temp_file_ela):
            try:
                os.remove(temp_file_ela)
            except Exception:
                pass
    return ela_pil_gray


def get_noise_map_gpu(image_tensor_gpu, target_size_wh=None):
    """Generates a noise map by subtracting a blurred version from the grayscale image."""
    dev = image_tensor_gpu.device
    try:
        gray_tensor = TF.rgb_to_grayscale(image_tensor_gpu)
        blurred_gaussian = TF.gaussian_blur(gray_tensor, kernel_size=[5, 5], sigma=[1.0, 1.0])
        noise_map = torch.abs(gray_tensor - blurred_gaussian)
        if target_size_wh:
            noise_map = F_torch.interpolate(noise_map.unsqueeze(0), size=(target_size_wh[1], target_size_wh[0]),
                                            mode='area').squeeze(0)
        return noise_map
    except Exception as e:
        print(f"    [Feature Extraction] Noise map generation failed: {e}")
        h, w = (target_size_wh[1], target_size_wh[0]) if target_size_wh else (
        image_tensor_gpu.shape[1], image_tensor_gpu.shape[2])
        return torch.zeros((1, h, w), device=dev, dtype=torch.float32)


def get_highpass_map_gpu(image_tensor_gpu, target_size_wh=None):
    """Generates a high-pass filter map using Sobel edge detection."""
    dev = image_tensor_gpu.device
    try:
        gray_tensor = TF.rgb_to_grayscale(image_tensor_gpu).unsqueeze(0)
        sobel_x_kernel = torch.tensor([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]], device=dev).reshape(1, 1, 3, 3)
        sobel_y_kernel = torch.tensor([[-1., -2., -1.], [0., 0., 0.], [1., 2., 1.]], device=dev).reshape(1, 1, 3, 3)
        sobel_x = F_torch.conv2d(gray_tensor, sobel_x_kernel, padding=1)
        sobel_y = F_torch.conv2d(gray_tensor, sobel_y_kernel, padding=1)
        magnitude = torch.sqrt(sobel_x ** 2 + sobel_y ** 2)
        min_val, max_val = torch.min(magnitude), torch.max(magnitude)
        magnitude = (magnitude - min_val) / (max_val - min_val + 1e-9)
        highpass_map = magnitude.squeeze(0)
        if target_size_wh:
            highpass_map = F_torch.interpolate(highpass_map.unsqueeze(0), size=(target_size_wh[1], target_size_wh[0]),
                                               mode='area').squeeze(0)
        return highpass_map
    except Exception as e:
        print(f"    [Feature Extraction] High-pass map generation failed: {e}")
        h, w = (target_size_wh[1], target_size_wh[0]) if target_size_wh else (
        image_tensor_gpu.shape[1], image_tensor_gpu.shape[2])
        return torch.zeros((1, h, w), device=dev, dtype=torch.float32)


def get_dct_map_gpu(image_tensor_gpu, target_size_wh=None, block_size=config.DCT_COEFF_SIZE):
    """Generates a map of low-frequency DCT coefficients."""
    dev = image_tensor_gpu.device
    try:
        gray_tensor = TF.rgb_to_grayscale(image_tensor_gpu)
        gray_numpy_hw = gray_tensor.squeeze(0).cpu().numpy()
        dct_coeffs_cv = cv2.dct(gray_numpy_hw.astype(np.float32))

        h_block = min(block_size, dct_coeffs_cv.shape[0])
        w_block = min(block_size, dct_coeffs_cv.shape[1])
        dct_low_freq_cv = dct_coeffs_cv[:h_block, :w_block]

        log_dct_cv = np.log(np.abs(dct_low_freq_cv) + 1e-9)
        dct_map_vis_np = cv2.normalize(log_dct_cv, None, 0, 1.0, cv2.NORM_MINMAX, dtype=cv2.CV_32F)

        dct_map_vis_tensor = torch.from_numpy(dct_map_vis_np).to(dev).unsqueeze(0)

        if target_size_wh:
            dct_map_resized = F_torch.interpolate(dct_map_vis_tensor.unsqueeze(0),
                                                  size=(target_size_wh[1], target_size_wh[0]), mode='bilinear',
                                                  align_corners=False).squeeze(0)
        else:
            dct_map_resized = dct_map_vis_tensor
        return dct_map_resized
    except Exception as e:
        print(f"    [Feature Extraction] DCT map generation failed: {e}")
        h, w = (target_size_wh[1], target_size_wh[0]) if target_size_wh else (
        image_tensor_gpu.shape[1], image_tensor_gpu.shape[2])
        return torch.zeros((1, h, w), device=dev, dtype=torch.float32)


def get_texture_map_gpu(image_tensor_gpu, target_size_wh=None, P=config.LBP_POINTS, R=config.LBP_RADIUS):
    """Generates a Local Binary Pattern (LBP) texture map."""
    dev = image_tensor_gpu.device
    try:
        gray_numpy = TF.rgb_to_grayscale(image_tensor_gpu).squeeze(0).cpu().numpy()
        gray_uint8 = (gray_numpy * 255).astype(np.uint8)

        lbp = skimage_lbp(gray_uint8, P, R, method='uniform')
        lbp_normalized = (lbp / (P + 2)).astype(np.float32)  # Normalize by max possible value

        lbp_tensor = torch.from_numpy(lbp_normalized).to(dev).unsqueeze(0)

        if target_size_wh:
            lbp_tensor = F_torch.interpolate(lbp_tensor.unsqueeze(0), size=(target_size_wh[1], target_size_wh[0]),
                                             mode='nearest').squeeze(0)
        return lbp_tensor
    except Exception as e:
        print(f"    [Feature Extraction] LBP texture map generation failed: {e}")
        h, w = (target_size_wh[1], target_size_wh[0]) if target_size_wh else (
        image_tensor_gpu.shape[1], image_tensor_gpu.shape[2])
        return torch.zeros((1, h, w), device=dev, dtype=torch.float32)

