# Data Augmentation Pipeline

15+ image augmentation techniques from scratch (OpenCV/NumPy), plus Albumentations and TorchVision pipelines.

---

## Techniques

**Basic** — implemented from scratch with NumPy/OpenCV
`HFlip · VFlip · Rotate · Zoom · Brightness · Contrast · GaussianNoise · Blur · HueShift · Translate`

**Advanced** — research-paper techniques
| Technique | Paper | Use case |
|-----------|-------|----------|
| CutOut | Devries et al. 2017 | Prevent over-reliance on single feature |
| MixUp | Zhang et al. 2018 | Smooth decision boundaries |
| Mosaic | YOLOv4 | Small-object detection |
| Elastic Distortion | Simard et al. 2003 | Medical image augmentation |

**Library Pipelines**
- Albumentations (fastest, Kaggle standard)
- TorchVision transforms (PyTorch native)

---

## Setup & Run

```bash
pip install -r requirements.txt

# Full demo + generate 20 augmented images
python augment.py

# On your own image, generate 50 files
python augment.py --image photo.jpg --generate 50
```

---

## Structure

```
5_augmentation_pipeline/
├── augment.py              # All augmentation code
├── requirements.txt
└── outputs/
    ├── basic_augmentations.png
    ├── advanced_augmentations.png
    ├── albumentations_pipeline.png
    ├── torchvision_pipeline.png
    └── augmented/          # Generated dataset images
```

---


