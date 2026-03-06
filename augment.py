"""
augment.py — Data Augmentation Pipeline
Implements 15+ augmentation techniques from scratch (OpenCV/NumPy),
then demonstrates the Albumentations library and TorchVision transforms.
Usage:
    python augment.py
    python augment.py --image photo.jpg --generate 30
"""

import argparse
import os
import random
import cv2
import numpy as np
import matplotlib.pyplot as plt

os.makedirs("outputs",            exist_ok=True)
os.makedirs("outputs/augmented",  exist_ok=True)
os.makedirs("assets",             exist_ok=True)


def make_test_image(path: str = "assets/original.png") -> np.ndarray:
    """Create a synthetic test image if none is provided."""
    if not os.path.exists(path):
        img = np.ones((224, 224, 3), dtype=np.uint8) * 200
        cv2.circle(img,    (112, 112), 80, (41, 128, 185), -1)
        cv2.rectangle(img, (30,  160), (100, 210), (39, 174, 96),  -1)
        cv2.rectangle(img, (130, 160), (200, 210), (192, 57, 43),  -1)
        cv2.imwrite(path, img)
    return cv2.imread(path)


# ── Basic Augmentations ────────────────────────────────────────────────────────

def hflip(img: np.ndarray) -> np.ndarray:
    """Horizontal mirror flip."""
    return cv2.flip(img, 1)


def vflip(img: np.ndarray) -> np.ndarray:
    """Vertical mirror flip."""
    return cv2.flip(img, 0)


def rotate(img: np.ndarray, angle: float | None = None) -> np.ndarray:
    """Rotate image by a random angle in [-30°, 30°] with reflection padding."""
    angle = angle if angle is not None else random.uniform(-30, 30)
    h, w  = img.shape[:2]
    M     = cv2.getRotationMatrix2D((w//2, h//2), angle, 1.0)
    return cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REFLECT)


def zoom(img: np.ndarray, factor: float | None = None) -> np.ndarray:
    """Zoom in (crop) or out (pad), keeping original image size."""
    factor = factor if factor is not None else random.uniform(0.8, 1.2)
    h, w   = img.shape[:2]
    nh, nw = int(h*factor), int(w*factor)
    resized = cv2.resize(img, (nw, nh))
    if factor > 1.0:
        y1, x1 = (nh-h)//2, (nw-w)//2
        return resized[y1:y1+h, x1:x1+w]
    result = np.zeros_like(img)
    y1, x1 = (h-nh)//2, (w-nw)//2
    result[y1:y1+nh, x1:x1+nw] = resized
    return result


def brightness(img: np.ndarray, factor: float | None = None) -> np.ndarray:
    """Scale the V (value) channel in HSV to adjust brightness."""
    factor = factor if factor is not None else random.uniform(0.6, 1.4)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[:,:,2] = np.clip(hsv[:,:,2]*factor, 0, 255)
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)


def contrast(img: np.ndarray) -> np.ndarray:
    """Apply random contrast scaling: output = alpha*input + beta."""
    alpha = random.uniform(0.7, 1.3)
    beta  = random.uniform(-30, 30)
    return cv2.convertScaleAbs(img, alpha=alpha, beta=beta)


def gaussian_noise(img: np.ndarray, std: float | None = None) -> np.ndarray:
    """Add zero-mean Gaussian noise."""
    std = std if std is not None else random.uniform(5, 25)
    return np.clip(img.astype(np.float32) + np.random.normal(0, std, img.shape), 0, 255).astype(np.uint8)


def blur(img: np.ndarray) -> np.ndarray:
    """Apply Gaussian blur with a random kernel size."""
    k = random.choice([3, 5, 7])
    return cv2.GaussianBlur(img, (k, k), 0)


def hue_shift(img: np.ndarray, shift: int | None = None) -> np.ndarray:
    """Shift the hue channel by a random amount."""
    shift = shift if shift is not None else random.randint(-20, 20)
    hsv   = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.int32)
    hsv[:,:,0] = (hsv[:,:,0]+shift) % 180
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)


def translate(img: np.ndarray) -> np.ndarray:
    """Shift image horizontally and vertically by a random offset."""
    h, w = img.shape[:2]
    tx, ty = random.randint(-w//6, w//6), random.randint(-h//6, h//6)
    M = np.float32([[1,0,tx],[0,1,ty]])
    return cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REFLECT)


# ── Advanced Augmentations ─────────────────────────────────────────────────────

def cutout(img: np.ndarray, n: int = 3) -> np.ndarray:
    """
    CutOut: zero out n random rectangular patches.
    Forces the model to use the full image, not just the most salient region.
    Paper: https://arxiv.org/abs/1708.04552
    """
    result   = img.copy()
    h, w     = img.shape[:2]
    hole_sz  = min(h, w) // 5
    for _ in range(n):
        cx, cy = random.randint(0, w), random.randint(0, h)
        x1, y1 = max(0, cx-hole_sz//2), max(0, cy-hole_sz//2)
        x2, y2 = min(w, cx+hole_sz//2), min(h, cy+hole_sz//2)
        result[y1:y2, x1:x2] = 0
    return result


def mixup(img1: np.ndarray, img2: np.ndarray, alpha: float = 0.4) -> tuple:
    """
    MixUp: blend two images with a Beta-distributed weight.
    Labels must be mixed accordingly: label = lam*l1 + (1-lam)*l2.
    Paper: https://arxiv.org/abs/1710.09412
    """
    lam    = np.random.beta(alpha, alpha)
    img2_r = cv2.resize(img2, (img1.shape[1], img1.shape[0]))
    return cv2.addWeighted(img1, lam, img2_r, 1-lam, 0), lam


def mosaic(images: list, size: int = 224) -> np.ndarray:
    """
    Mosaic: tile 4 images into a single image.
    Used in YOLOv4/v5/v8 to train on small-object-rich scenes.
    """
    assert len(images) == 4
    h = size // 2
    tiles = [cv2.resize(im, (h, h)) for im in images]
    return np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:])])


def elastic(img: np.ndarray, alpha: float = 50, sigma: float = 5) -> np.ndarray:
    """
    Elastic distortion: locally displace pixels using a smooth random field.
    Key for medical image augmentation.
    """
    h, w  = img.shape[:2]
    dx    = cv2.GaussianBlur(np.random.randn(h,w).astype(np.float32),(17,17),sigma)*alpha
    dy    = cv2.GaussianBlur(np.random.randn(h,w).astype(np.float32),(17,17),sigma)*alpha
    x, y  = np.meshgrid(np.arange(w), np.arange(h))
    map_x = np.clip(x+dx, 0, w-1).astype(np.float32)
    map_y = np.clip(y+dy, 0, h-1).astype(np.float32)
    return cv2.remap(img, map_x, map_y, cv2.INTER_LINEAR)


# ── Albumentations Pipeline ────────────────────────────────────────────────────

def albumentations_demo(img: np.ndarray) -> None:
    """Apply an Albumentations pipeline to generate 7 diverse augmentations."""
    try:
        import albumentations as A
        pipeline = A.Compose([
            A.HorizontalFlip(p=0.5),
            A.ShiftScaleRotate(shift_limit=0.1, scale_limit=0.2, rotate_limit=30, p=0.7),
            A.OneOf([A.GaussNoise(p=1), A.GaussianBlur(p=1), A.MotionBlur(p=1)], p=0.5),
            A.OneOf([A.RandomBrightnessContrast(p=1), A.HueSaturationValue(p=1)], p=0.6),
            A.CoarseDropout(max_holes=8, max_height=32, max_width=32, p=0.5),
        ])
        augmented = [pipeline(image=img)["image"] for _ in range(7)]
        _grid([img]+augmented, ["Original"]+[f"Aug #{i}" for i in range(1,8)],
              "albumentations_pipeline.png", "Albumentations Pipeline (7 samples)", cols=4)
    except ImportError:
        print("[WARN] albumentations not installed. Run: pip install albumentations")


# ── TorchVision Transforms ─────────────────────────────────────────────────────

def torchvision_demo(img: np.ndarray) -> None:
    """Apply a TorchVision transform pipeline and generate 7 augmented images."""
    try:
        import torch
        import torchvision.transforms as T
        from PIL import Image

        pil_img   = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        pipeline  = T.Compose([
            T.RandomHorizontalFlip(),
            T.RandomCrop(img.shape[0], padding=16, padding_mode="reflect"),
            T.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.1),
            T.RandomRotation(20),
            T.RandomPerspective(distortion_scale=0.2, p=0.5),
        ])
        results = []
        for _ in range(7):
            out = pipeline(pil_img)
            results.append(cv2.cvtColor(np.array(out), cv2.COLOR_RGB2BGR))
        _grid([img]+results, ["Original"]+[f"Aug #{i}" for i in range(1,8)],
              "torchvision_pipeline.png", "TorchVision Transforms (7 samples)", cols=4)
    except ImportError:
        print("[WARN] torchvision not installed. Run: pip install torchvision")


# ── Visualisation Helpers ──────────────────────────────────────────────────────

def _grid(images: list, labels: list, fname: str, title: str, cols: int = 5) -> None:
    """Save a grid of images."""
    rows = (len(images) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(4*cols, 4*rows))
    axes = axes.flat
    for ax, im, lb in zip(axes, images, labels):
        ax.imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB)); ax.set_title(lb, fontsize=9); ax.axis("off")
    for ax in list(axes)[len(images):]:
        ax.axis("off")
    plt.suptitle(title, fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(f"outputs/{fname}", dpi=130)
    plt.close()
    print(f"Saved: outputs/{fname}")


def showcase_basic(img: np.ndarray) -> None:
    """Save a 2×5 grid of basic augmentation results."""
    ops = [
        ("Original",      img),
        ("H-Flip",        hflip(img)),
        ("Rotate +20°",   rotate(img, 20)),
        ("Zoom In 1.3×",  zoom(img, 1.3)),
        ("Brightness",    brightness(img, 1.5)),
        ("Contrast",      contrast(img)),
        ("Gauss Noise",   gaussian_noise(img)),
        ("Blur",          blur(img)),
        ("Hue Shift",     hue_shift(img, 30)),
        ("Translate",     translate(img)),
    ]
    _grid([o[1] for o in ops], [o[0] for o in ops], "basic_augmentations.png", "Basic Augmentations")


def showcase_advanced(img: np.ndarray) -> None:
    """Save a 2×3 grid of advanced augmentation results."""
    img2 = np.roll(img, 50, axis=1)
    mixed, lam = mixup(img, img2)
    ops = [
        ("Original",              img),
        (f"MixUp λ={lam:.2f}",   mixed),
        ("CutOut (3 holes)",      cutout(img)),
        ("Elastic Distortion",    elastic(img)),
        ("Mosaic (4 images)",     mosaic([img, img2, hflip(img), rotate(img2)])),
        ("CutOut + Rotate",       cutout(rotate(img))),
    ]
    _grid([o[1] for o in ops], [o[0] for o in ops],
          "advanced_augmentations.png", "Advanced Augmentations", cols=3)


def generate_dataset(img: np.ndarray, n: int = 20) -> None:
    """Generate n random augmented images and save to outputs/augmented/."""
    transforms = [hflip, vflip, rotate, zoom, brightness, contrast,
                  gaussian_noise, blur, hue_shift, translate]
    for i in range(n):
        out = img.copy()
        for t in random.sample(transforms, k=random.randint(2, 4)):
            out = t(out)
        cv2.imwrite(f"outputs/augmented/{i:04d}.png", out)
    print(f"Saved {n} augmented images to outputs/augmented/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--image",    default=None, help="Path to source image")
    parser.add_argument("--generate", default=20,   type=int, help="Number of augmented images to save")
    args = parser.parse_args()

    img = cv2.imread(args.image) if args.image else make_test_image()
    print(f"Source image: {img.shape[1]}×{img.shape[0]}")

    showcase_basic(img)
    showcase_advanced(img)
    albumentations_demo(img)
    torchvision_demo(img)
    generate_dataset(img, n=args.generate)

    print("\nDone.")
