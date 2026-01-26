import argparse
import os
import cv2 # pyright: ignore[reportMissingImports]
import shutil
import torch
from PIL import Image
from SwinIR_wrapper import SwinIR_SR

def process_image(file_path, output_path, sr_model):
    """
    Applies Gaussian Blur, SwinIR Upscaling, and Resizing to a single image.
    """
    try:
        # 1. Read the image
        img = cv2.imread(file_path, cv2.IMREAD_COLOR)
        if img is None:
            print(f"Error: Could not read image {file_path}")
            return

        # 2. Apply Gaussian blur (Kernel 7x7)
        blurred_image = cv2.GaussianBlur(img, (7, 7), 0)

        # 3. Upscale using SwinIR
        # The wrapper returns the upscaled image as a numpy array
        img_hq = sr_model.upscale(blurred_image)

        # 4. Resize (Thumbnail) using PIL
        # Convert OpenCV (BGR) to PIL (RGB)
        img_rgb = cv2.cvtColor(img_hq, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(img_rgb)

        # Define max size
        max_size = (512, 512)
        pil_img.thumbnail(max_size, Image.Resampling.LANCZOS)

        # 5. Save the final image
        pil_img.save(output_path)
        
        # Clear GPU cache to prevent OOM errors
        torch.cuda.empty_cache()
        print(f"Processed: {output_path}")

    except Exception as e:
        print(f"Failed to process {file_path}: {e}")

def main():
    # Initialize Argument Parser
    parser = argparse.ArgumentParser(description="Image Restoration Tool (Blur -> SwinIR -> Resize)")
    
    # Create a mutually exclusive group so user can't use -input and -folder at the same time
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("-input", type=str, help="Path to a single image file (e.g., image.jpg)")
    group.add_argument("-folder", type=str, help="Path to a folder of images")

    args = parser.parse_args()

    # Initialize SwinIR Model once
    print("Initializing SwinIR Model...")
    sr = SwinIR_SR(model_type='real_sr', scale=4)

    # --- MODE 1: Single Image ---
    if args.input:
        if not os.path.exists(args.input):
            print(f"Error: File '{args.input}' not found.")
            return

        filename = os.path.basename(args.input)
        name, ext = os.path.splitext(filename)
        
        # Create output filename (e.g., 'image_daybreak.jpg')
        output_path = f"{name}_daybreak{ext}"
        
        process_image(args.input, output_path, sr)
        print("Done.")

    # --- MODE 2: Folder of Images ---
    elif args.folder:
        input_dir = args.folder
        if not os.path.exists(input_dir):
            print(f"Error: Directory '{input_dir}' not found.")
            return

        # Create output directory
        output_dir = f"{input_dir}_daybreak"
        os.makedirs(output_dir, exist_ok=True)
        print(f"Output directory created: {output_dir}")

        files = os.listdir(input_dir)
        
        # Process .jpg files
        jpg_files = [f for f in files if f.lower().endswith(('.jpg', '.jpeg'))]
        print(f"Found {len(jpg_files)} images to process.")

        for filename in jpg_files:
            file_path = os.path.join(input_dir, filename)
            output_path = os.path.join(output_dir, filename)
            process_image(file_path, output_path, sr)

        # Copy .txt files
        txt_files = [f for f in files if f.lower().endswith('.txt')]
        print(f"Copying {len(txt_files)} text files...")
        
        for filename in txt_files:
            src_path = os.path.join(input_dir, filename)
            dst_path = os.path.join(output_dir, filename)
            shutil.copy(src_path, dst_path)

        print("All operations completed.")

if __name__ == "__main__":
    main()