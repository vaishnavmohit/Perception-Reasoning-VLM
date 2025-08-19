import json
from pathlib import Path

def read_sample(json_path, test_id, m, n):
    """
    Reads the sample set from the JSON file and extracts the required images.
    
    Args:
        json_path (str): Path to the JSON file.
        uid (str): Unique ID for the test sample.
        m (int): Number of positive samples to select.
        n (int): Number of negative samples to select.
    
    Returns:
        tuple: (list of selected image paths, test image path, concept, caption)
    """
    try:
        with open(json_path, "r") as file:
            data = json.load(file)
        
        # Find the sample with the specified UID
        sample = next((item for item in data if item["test_id"] == test_id), None)
        if not sample:
            raise ValueError(f"Sample with test_id {test_id} not found.")
        
        positive_samples = sample["imagefiles"]["cat_2"][:m]
        negative_samples = sample["imagefiles"]["cat_1"][:n]
        test_image = sample["testfiles"]["testimage"]
        test_cat = sample["testfiles"]["category"]
        concept = sample["concept"] 
        caption = sample["caption"] 
        uid = sample["uid"]
        commonsense = None
        
        image_paths = positive_samples + negative_samples + [test_image]
        return image_paths, concept, caption, uid, test_cat, commonsense
    except Exception as e:
        print(f"Error reading JSON sample: {e}")
        raise

