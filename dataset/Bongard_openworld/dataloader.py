import json
import random
from pathlib import Path

class BongardDataLoader:
    """
    An iterator for loading test samples from a Bongard dataset.
    """
    def __init__(self, json_file, pos_per_sample=1, neg_per_sample=1):
        """
        Initialize the data loader.

        Args:
            json_file (str or Path): Path to the rearranged Bongard JSON file.
            pos_per_sample (int): Number of positive samples per test sample.
            neg_per_sample (int): Number of negative samples per test sample.
        """
        self.json_file = Path(json_file)
        self.pos_per_sample = pos_per_sample
        self.neg_per_sample = neg_per_sample
        self._load_data()
        self.index = 0

    def _load_data(self):
        """Load and organize data into positives and negatives."""
        with self.json_file.open("r") as f:
            data = json.load(f)
        
        # Separate positive and negative samples
        self.pos_samples = [sample for sample in data if "pos" in sample["test_id"]]
        self.neg_samples = [sample for sample in data if "neg" in sample["test_id"]]
        
        # Shuffle data for randomness
        random.shuffle(self.pos_samples)
        random.shuffle(self.neg_samples)

        # Ensure the dataset is sufficient
        if len(self.pos_samples) < self.pos_per_sample or len(self.neg_samples) < self.neg_per_sample:
            raise ValueError("Insufficient positive or negative samples in the dataset.")
        
        # Total number of test samples that can be generated
        self.total_samples = min(len(self.pos_samples) // self.pos_per_sample, 
                                 len(self.neg_samples) // self.neg_per_sample)

    def __iter__(self):
        """Return the iterator object."""
        return self

    def __next__(self):
        """Return the next test sample."""
        if self.index >= self.total_samples:
            raise StopIteration
        
        # Get a batch of positive and negative samples
        start_pos = self.index * self.pos_per_sample
        start_neg = self.index * self.neg_per_sample
        pos_batch = self.pos_samples[start_pos:start_pos + self.pos_per_sample]
        neg_batch = self.neg_samples[start_neg:start_neg + self.neg_per_sample]
        
        # Extract metadata for this test sample
        test_sample_metadata = {
            "concept": pos_batch[0]["concept"],  # Assuming concept is the same across samples
            "commonSense": pos_batch[0]["commonSense"],
            "testfile": {
                "category": pos_batch[0]["testfiles"]["category"],
                "testimage": pos_batch[0]["testfiles"]["testimage"]
            }
        }
        
        self.index += 1
        return {
            "positives": pos_batch,
            "negatives": neg_batch,
            **test_sample_metadata
        }

# Usage example
dataset_path = "$HOME/code/NS-Reasoner/rearranged_bongard.json"

# Initialize the iterator
dataloader = BongardDataLoader(dataset_path, pos_per_sample=2, neg_per_sample=2)

# Iterate over test samples
for i, test_sample in enumerate(dataloader):
    import pdb; pdb.set_trace()
    print(f"Test sample {i + 1}: {test_sample}")
    if i >= 0:  # Display only the first 3 samples for inspection
        break
