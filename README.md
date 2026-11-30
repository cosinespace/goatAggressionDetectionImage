# Goat Headbutt Detection

A small YOLO11n object detector that finds headbutts in video of goats in pens. The aim is to flag aggressive behaviour automatically so it can be reviewed without watching hours of footage

This is an experiment on a very small dataset, so the main point of the repo is the process and what I learned about overfitting and not a finished product

## Results

Four training runs, each changing one thing from the baseline. Scores are on the held-out test split (clips the model never saw in training or validation)

| Run | Precision | Recall | mAP50 | mAP50-95 | Val mAP50 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| baseline | 0.541 | 0.778 | 0.604 | 0.237 | 0.861 |
| augmentation | 0.345 | 0.111 | 0.062 | 0.026 | 0.876 |
| frozen backbone | 0.107 | 0.111 | 0.057 | 0.037 | 0.748 |
| augmented + frozen | 0.477 | 0.111 | 0.121 | 0.107 | 0.805 |

What stood out:

- The plain baseline generalised best. It found 7 of the 9 test boxes
- The augmented run had the best validation score and the worst test score. With a validation set this small, the validation numbers were not a reliable guide
- Freezing the backbone made training faster per epoch but did not reduce overfitting
- The gap between mAP50 and mAP50-95 for the baseline (about 0.37) means it finds the right area but the boxes are not tight
- The test set is 9 frames from only 3 clips, so these numbers are noisy so they should be treated as directional

## How it works

1. **Data**: video clips of normal and aggressive (collision/headbutt) behaviour. The clips came in different resolutions, which risks the model learning video metadata instead of behaviour, so every clip is cropped to the central 76% of the width and resized to 640x480
2. **Frames**: every 5th frame is extracted as a PNG
3. **Annotation**: headbutts are labelled as bounding boxes in CVAT and exported in YOLO format. Normal frames get empty label files so they act as negatives
4. **Split**: train/val/test is split **by clip, not by frame**, so near-identical frames from one clip never end up on both sides of the split (Random split, seed 67 HAHAH 67 JOKE AHHAAH
5. **Training**: YOLO11n with COCO pretrained weights, 60 epochs, patience 25, image size 640
6. **Experiments**: baseline, augmentation (flipud, rotation, HSV saturation and brightness), frozen backbone (first 10 layers), and augmentation plus frozen

## Repo contents

- `goat_full_run.ipynb`: the full pipeline as a marimo notebook (EDA, preprocessing, splitting, training, evaluation) with notes on each result.

## Running it

```bash
pip install ultralytics opencv-python pandas marimo
marimo edit goat_full_run.ipynb
```

The notebook expects the videos under `~/Documents/training_data/`. The footage is not included in this repo

## Next steps

- Try `close_mosaic=0` to see whether the recall drop in the augmented run is caused by mosaic augmentation switching off late in training
- Repeat the baseline across several seeds to see how much of the difference between runs is just noise
- Collect more clips. The biggest limit here is data and not the model (sad times i know)

## Tech

Python, Ultralytics YOLO11, OpenCV, CVAT, marimo.
