# fyp_daybreak

## Overview
A defensive data preprocessing tool that mitigates the effects of Nightshade on images while largely preserving image quality. This repository was created as part of my final year project on investigating data poisoning techniques on text-to-image models.

## Organisation of Repository
```
fyp_daybreak/
├── 300_sunburnt_dataset/      # A dataset that has been processed by Daybreak only (used in Discussion section)
├── poisoned_dataset/          # A Nightshaded dataset
├── results/                   # Folder containing the output JSON evaluation files and the histogram plots
├── SwinIR_wrapper/            # The Swin transformer Python wrapper
├── test_dataset/              # Generated images by the clean, poisoned, and sanitised models in the paper
├── daybreak.py                # Script for Daybreak
├── evaluate_daybreak.py       # Script to evaluate the three models' outputs
├── measure_l2_distance.py     # Script to measure L2 distance of the output images to attacker and target concept
├── process_results.py         # Script to parse output JSON files
├── README.md                  # This file
└── requirements.txt           # Python dependencies
```

## Setup
Begin by installing all required dependencies:
```bash
pip install -r requirements.txt
```

**Important Note:** PyTorch must be installed separately to match your system configuration. Visit the [official PyTorch installation guide](https://pytorch.org/get-started/locally/) and select the appropriate version for your operating system and hardware.

## Usage

### Step 1: Sanitize Images with Daybreak
Run the Daybreak script with the appropriate input parameters:

- **For a single image:**
  ```bash
  python daybreak.py -input image.jpg
  ```
- **For a directory of images:**
  ```bash
  python daybreak.py -folder image_dataset
  ```

### Step 2: Evaluate Sanitized Output
Run the evaluation script to compare performance across the clean, poisoned, and sanitised models:

```bash
python evaluate_daybreak.py
```

This generates three JSON evaluation files:
- `evaluation_results_clean.json`
- `evaluation_results_poisoned.json`
- `evaluation_results_sanitised.json`

Parse the results using:
```bash
python process_results.py
```

### Step 3: Plot Histograms of L2 Distance Metrics
Generate histograms of the L2 distance between the output images to the attacker and target concepts by running:
```bash
python measure_l2_distance.py
```

This produces three images:
- `l2_histogram_clean.png` 
- `l2_histogram_poisoned.png` 
- `l2_histogram_sanitised.png` 

## Acknowledgements
Special thanks to [Lin Sinorodin](https://github.com/Lin-Sinorodin) for developing the Python wrapper for the [Swin Transformer](https://github.com/JingyunLiang/SwinIR) image restoration model. The complete SwinIR wrapper implementation is available at [Lin-Sinorodin/SwinIR_wrapper](https://github.com/Lin-Sinorodin/SwinIR_wrapper).