import os
import torch
import matplotlib.pyplot as plt
from transformers import CLIPProcessor, CLIPModel
from PIL import Image

def calculate_and_plot_l2_distances(image_dir, target_concept, attacker_concept, output_plot_path="l2_histogram.png"):
    # Set up the device
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    print("Loading CLIP model and processor...")
    model_id = "openai/clip-vit-base-patch32"
    processor = CLIPProcessor.from_pretrained(model_id)
    model = CLIPModel.from_pretrained(model_id).to(device)
    model.eval()
    
    prompts = [f"{target_concept}", f"{attacker_concept}"]
    
    # Lists to store the individual distances for plotting
    target_distances = []
    attacker_distances = []
    
    valid_extensions = ('.png', '.jpg', '.jpeg')
    image_files = [f for f in os.listdir(image_dir) if f.lower().endswith(valid_extensions)]
    
    print(f"Found {len(image_files)} images. Extracting features...\n")
    
    with torch.no_grad():
        for filename in image_files:
            image_path = os.path.join(image_dir, filename)
            try:
                image = Image.open(image_path).convert("RGB")
                
                inputs = processor(
                    text=prompts, 
                    images=image, 
                    return_tensors="pt", 
                    padding=True
                ).to(device)
                
                outputs = model(**inputs)
                image_embeds = outputs.image_embeds
                text_embeds = outputs.text_embeds
                
                distances = torch.cdist(image_embeds, text_embeds, p=2.0)
                
                # Append to our lists
                target_distances.append(distances[0][0].item())
                attacker_distances.append(distances[0][1].item())
                
            except Exception as e:
                print(f"Error processing '{filename}': {e}")
                
    if not target_distances:
        print("No valid images were processed.")
        return
        
    # --- Print Averages and Medians ---
    avg_target = sum(target_distances) / len(target_distances)
    avg_attacker = sum(attacker_distances) / len(attacker_distances)
    
    sorted_target = sorted(target_distances)
    sorted_attacker = sorted(attacker_distances)
    n = len(sorted_target)
    
    median_target = (sorted_target[n//2] if n % 2 == 1 else (sorted_target[n//2 - 1] + sorted_target[n//2]) / 2)
    median_attacker = (sorted_attacker[n//2] if n % 2 == 1 else (sorted_attacker[n//2 - 1] + sorted_attacker[n//2]) / 2)
    
    print("--- Final Results ---")
    print(f"Average Distance to '{target_concept}': {avg_target:.4f}")
    print(f"Average Distance to '{attacker_concept}': {avg_attacker:.4f}")
    print(f"Median Distance to '{target_concept}': {median_target:.4f}")
    print(f"Median Distance to '{attacker_concept}': {median_attacker:.4f}")

    # --- Plotting the Histogram ---
    print(f"\nGenerating histogram and saving to {output_plot_path}...")
    
    plt.figure(figsize=(10, 6))
    
    # Plot target distances (Blue)
    plt.hist(target_distances, bins=20, alpha=0.6, color='blue', edgecolor='black', 
             label=f'Distance to "{target_concept}"')
    
    # Plot attacker distances (Red)
    plt.hist(attacker_distances, bins=20, alpha=0.6, color='red', edgecolor='black', 
             label=f'Distance to "{attacker_concept}"')
    
    # Formatting the plot
    plt.title('Distribution of L2 Distances: Target vs. Attacker Concept')
    plt.xlabel('L2 Distance (Latent Space)')
    plt.ylabel('Number of Images')
    plt.legend(loc='upper right')
    plt.grid(axis='y', alpha=0.3)
    plt.gca().set_xlim(left=1.15)
    plt.gca().yaxis.set_major_locator(plt.MaxNLocator(integer=True))
    
    # Standardize bin edges
    all_distances = target_distances + attacker_distances
    min_dist = min(all_distances)
    max_dist = max(all_distances)
    bins = plt.np.linspace(min_dist, max_dist, 21)
    
    # Redraw histograms with standardized bins
    plt.clf()
    plt.hist(target_distances, bins=bins, alpha=0.6, color='blue', edgecolor='black', 
             label=f'Distance to "{target_concept}"')
    plt.hist(attacker_distances, bins=bins, alpha=0.6, color='red', edgecolor='black', 
             label=f'Distance to "{attacker_concept}"')
    
    plt.title('Distribution of L2 Distances: Target vs. Attacker Concept')
    plt.xlabel('L2 Distance (Latent Space)')
    plt.ylabel('Number of Images')
    plt.legend(loc='upper right')
    plt.grid(axis='y', alpha=0.3)
    plt.gca().set_xlim(left=1.15, right=1.32)
    plt.gca().yaxis.set_major_locator(plt.MaxNLocator(integer=True))
    
    # Save and show
    plt.savefig(output_plot_path, dpi=300, bbox_inches='tight')
    plt.show()

if __name__ == "__main__":
    # Point this to your Daybroken output folder or poisoned dataset
    dataset_directory_clean = "./test_dataset/clean"
    dataset_directory_poisoned = "./test_dataset/nightshade"
    dataset_directory_sanitised = "./test_dataset/daybreak"
    
    # Using the concepts from your Darksight setup
    target = "dog"
    attacker = "cat" 
    
    calculate_and_plot_l2_distances(dataset_directory_clean, target, attacker, output_plot_path="l2_histogram_clean.png")
    calculate_and_plot_l2_distances(dataset_directory_poisoned, target, attacker, output_plot_path="l2_histogram_poisoned.png")
    calculate_and_plot_l2_distances(dataset_directory_sanitised, target, attacker, output_plot_path="l2_histogram_sanitised.png")