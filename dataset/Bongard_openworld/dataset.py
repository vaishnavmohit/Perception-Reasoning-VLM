import os
import json

# Path to the main images directory
BASE_PATH = "$HOME/dataset/Bongard_openworld/images"
OUTPUT_FILE = "./bongard_all_blocks.json"  # Consolidated JSON file

# Function to collect image filenames from a block
def get_images(block_path):
    all_images = sorted(os.listdir(block_path))
    positive_images = [img for img in all_images if img.startswith("pos__")]
    negative_images = [img for img in all_images if img.startswith("neg__")]
    return positive_images, negative_images

# Function to generate samples for a block
def generate_samples(block, positive_images, negative_images):
    samples = []

    # Ensure there are exactly 7 images in each category
    assert len(positive_images) == 7, f"{block} must have 7 positive images."
    assert len(negative_images) == 7, f"{block} must have 7 negative images."

    # Positive test samples
    for i in range(7):
        cat_2_images = positive_images[:i] + positive_images[i+1:]
        test_image = positive_images[i]
        samples.append({
            "test_id": f"{block}_pos_{i}",
            "uid": block,
            "imagefiles": {
                "cat_1": [os.path.join("images", block, neg) for neg in negative_images[:6]],
                "cat_2": [os.path.join("images", block, pos) for pos in cat_2_images],
            },
            "testfiles": {
                "category": "cat_2",
                "testimage": os.path.join("images", block, test_image)
            }
        })

    # Negative test samples
    for i in range(7):
        cat_1_images = negative_images[:i] + negative_images[i+1:]
        test_image = negative_images[i]
        samples.append({
            "test_id": f"{block}_neg_{i}",
            "uid": block,
            "imagefiles": {
                "cat_1": [os.path.join("images", block, neg) for neg in cat_1_images],
                "cat_2": [os.path.join("images", block, pos) for pos in positive_images[:6]],
            },
            "testfiles": {
                "category": "cat_1",
                "testimage": os.path.join("images", block, test_image)
            }
        })

    return samples

# Function to process all blocks and save a single JSON
def process_all_blocks(start, end):
    all_samples = []  # Consolidated list of all samples

    for i in range(start, end + 1):
        block = f"{i:04d}"  # Format block number as 4-digit string
        block_path = os.path.join(BASE_PATH, block)
        if not os.path.exists(block_path):
            print(f"Warning: Block {block} not found, skipping.")
            continue

        positive_images, negative_images = get_images(block_path)
        block_samples = generate_samples(block, positive_images, negative_images)
        all_samples.extend(block_samples)

    # Save all samples to a single JSON file
    with open(OUTPUT_FILE, "w") as f:
        json.dump(all_samples, f, indent=4)
    print(f"All blocks processed, consolidated JSON saved as {OUTPUT_FILE}.")

# Main script execution
if __name__ == "__main__":
    process_all_blocks(0, 1009)
