# fyp_daybreak
A defensive tool that mitigates the effects of Nightshade on images while largely preserving image quality. For my Final Year Project.

## Organisation of Repository
```
fyp_daybreak/
├── 300_sunburnt_dataset/      # A dataset that has been processed by Daybreak only (can be ignored)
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
Install dependencies using `pip install -r requirements.txt`
Note that you will also need to install PyTorch, head to [this link](https://pytorch.org/get-started/locally/) to install PyTorch according to your system's requirements.

## Usage

### Step 1: Run Daybreak
Run `python daybreak.py`, there are different arguments for if you're treating a single image or a folder of images.
- `python daybreak.py -input image.jpg` for single images
- `python daybreak.py -folder image_dataset` for folders of images

### Step 2: Evaluate Daybreak
`python evaluate_daybreak.py`. It will output three files, `evaluation_results_clean.json`, `evaluation_results_poisoned.json`, `evaluation_results_poisoned.json`. You can parse the JSON files using `python process_results.py`.

### Step 3: Plot histograms of L2 distance
`python measure_l2_distance.py`. It will output three files, `l2_histogram_clean.png`, `l2_histogram_poisoned.png`, and `l2_histogram_sanitised.png`.

## Acknowledgements
Thank you to [Lin Sinorodin](https://github.com/Lin-Sinorodin) for creating a wrapper for the [Swin Transformer](https://github.com/JingyunLiang/SwinIR)! The SwinIR wrapper repository can be found [here](https://github.com/Lin-Sinorodin/SwinIR_wrapper). 