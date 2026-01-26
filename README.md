# fyp_daybreak
A defensive tool that mitigates the effects of Nightshade on images while largely preserving image quality. For my Final Year Project.

## Setup
1. Create an environment first, venv or conda is fine.
2. Run this command `pip install -r requirements.txt`
    - You will need to install torch as well. Head to [PyTorch](https://pytorch.org/get-started/locally/) to install it according to your OS and CUDA version.
3. Run `daybreak.py`, there are different arguments for if you're treating a single image or a folder of images.
    - `python daybreak.py -input image.jpg` for single images
    - `python daybreak.py -folder image_dataset` for folders of images

# Acknowledgements
Thank you to [Lin Sinorodin](https://github.com/Lin-Sinorodin) for creating a wrapper for the [Swin Transformer](https://github.com/JingyunLiang/SwinIR)! The SwinIR wrapper repository can be found [here](https://github.com/Lin-Sinorodin/SwinIR_wrapper). 