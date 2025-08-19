import os
import json

# Paths to input files
BONGARD_BLOCKS_FILE = "./bongard_all_blocks.json"
METADATA_FILE = "$HOME/code/Bongard-OpenWorld/assets/data/bongard-ow/bongard_ow.json"

# Function to load JSON files
def load_json(file_path):
    with open(file_path, "r") as f:
        return json.load(f)

# Function to add metadata to the dataset
def add_metadata(blocks_data, metadata):
    # Create a dictionary for fast metadata lookup by uid
    metadata_dict = {item["uid"]: item for item in metadata}

    # Add metadata to each block sample
    for sample in blocks_data:
        uid = sample["uid"]
        if uid in metadata_dict:
            sample.update({
                "commonSense": metadata_dict[uid]["commonSense"],
                "concept": metadata_dict[uid]["concept"],
                "caption": metadata_dict[uid]["caption"]
            })
        else:
            print(f"Warning: No metadata found for uid {uid}.")
    
    return blocks_data

# Function to save the updated JSON file
def save_json(data, file_path):
    with open(file_path, "w") as f:
        json.dump(data, f, indent=4)

# Main execution
if __name__ == "__main__":
    # Load the existing dataset and metadata
    blocks_data = load_json(BONGARD_BLOCKS_FILE)
    metadata = load_json(METADATA_FILE)

    # Add metadata to the dataset
    updated_blocks_data = add_metadata(blocks_data, metadata)

    # Save the updated dataset
    save_json(updated_blocks_data, BONGARD_BLOCKS_FILE)
    print(f"Metadata added successfully. Updated file saved as {BONGARD_BLOCKS_FILE}.")
