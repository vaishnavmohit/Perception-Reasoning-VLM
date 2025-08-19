import json
from pathlib import Path

"""
Here’s how this function work:

Load the JSON File: Read the bongard_all_blocks.json file.
Organize Data by UID: Group all test samples (positive and negative) for each UID separately.
Reorganize Samples:
Take one positive and one negative sample from each UID in a round-robin manner.
Repeat the process, incrementally adding the next positive and negative samples from each UID.
Save the Output: Write the reorganized structure back to a new JSON file.

Step 1: The dataset is grouped by UID for easier access to samples for each UID.
Step 2: The code iterates over all UIDs in a round-robin manner, taking one positive and one negative sample for each round.
Step 3: It ensures that every UID contributes evenly, creating a balanced dataset.
Step 4: The output is written to a new JSON file in the desired format.

"""
# Load the dataset
input_file = Path("$HOME/code/NS-Reasoner/bongard_all_blocks.json")
output_file = Path("$HOME/code/NS-Reasoner/rearranged_bongard.json")

with input_file.open("r") as f:
    data = json.load(f)

# Organize by UID
uid_groups = {}
for sample in data:
    uid = sample["uid"]
    if uid not in uid_groups:
        uid_groups[uid] = {"pos": [], "neg": []}
    if "pos" in sample["test_id"]:
        uid_groups[uid]["pos"].append(sample)
    elif "neg" in sample["test_id"]:
        uid_groups[uid]["neg"].append(sample)

# Rearrange samples
rearranged_samples = []
max_pos_neg_count = max(len(uid_groups[uid]["pos"]) for uid in uid_groups)

for i in range(max_pos_neg_count):
    for uid in sorted(uid_groups.keys()):  # Sort UIDs to maintain order
        if i < len(uid_groups[uid]["pos"]):
            rearranged_samples.append(uid_groups[uid]["pos"][i])
        if i < len(uid_groups[uid]["neg"]):
            rearranged_samples.append(uid_groups[uid]["neg"][i])

# Save to output file
with output_file.open("w") as f:
    json.dump(rearranged_samples, f, indent=4)

print(f"Reorganized dataset saved to {output_file}")
