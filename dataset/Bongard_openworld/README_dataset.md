# Bongard OpenWorld Dataset  

This document provides an overview of the **Bongard OpenWorld Dataset**, its structure, and details about how it is organized, along with usage guidelines.

---

## Dataset Structure  

The dataset contains images grouped into multiple folders, where each folder corresponds to a unique identifier (`uid`). Each folder contains both **positive** and **negative** examples. The dataset also includes test samples and associated metadata to evaluate classification models.

### Folder Organization  

The main directory for the images is:

```
$HOME/dataset/Bongard_openworld/images
```

Each subfolder is named with a 4-digit identifier (`0000` to `1009`) and contains 14 images:  
- **7 Positive Images**: Named `pos__*.jpg`  
- **7 Negative Images**: Named `neg__*.jpg`  

---

## Dataset JSON  

The consolidated dataset is stored in a single JSON file:  

```
bongard_all_blocks.json
```

### JSON Structure  

The file is organized as a flat list of test cases. Each entry represents a single test sample with the following fields:  

#### Key Fields  

1. **`test_id`**: A unique identifier for the test sample (e.g., `0000_pos_0`).  
2. **`uid`**: The folder ID corresponding to the sample (e.g., `0000`).  
3. **`imagefiles`**: Contains the two categories of images for the test:  
    - **`cat_1`**: List of 6 negative images.  
    - **`cat_2`**: List of 6 positive images.  
4. **`testfiles`**: Contains information about the test case:  
    - **`category`**: The category being tested (`cat_1` or `cat_2`).  
    - **`testimage`**: The query image used for evaluation.  
5. **`commonSense`**: Indicates whether the sample requires common sense knowledge (binary `0` or `1`).  
6. **`concept`**: A description of the concept illustrated in the folder.  
7. **`caption`**: A human-readable caption for the concept.

---

### Example JSON Entry  

```json
{
    "test_id": "0002_pos_0",
    "uid": "0002",
    "imagefiles": {
        "cat_1": [
            "images/0002/neg__0.jpg",
            "images/0002/neg__1.jpg",
            "images/0002/neg__2.jpg",
            "images/0002/neg__3.jpg",
            "images/0002/neg__4.jpg",
            "images/0002/neg__5.jpg"
        ],
        "cat_2": [
            "images/0002/pos__1.jpg",
            "images/0002/pos__2.jpg",
            "images/0002/pos__3.jpg",
            "images/0002/pos__4.jpg",
            "images/0002/pos__5.jpg",
            "images/0002/pos__6.jpg"
        ]
    },
    "testfiles": {
        "category": "cat_2",
        "testimage": "images/0002/pos__0.jpg"
    },
    "commonSense": "0",
    "concept": "bunch branches green plant",
    "caption": "A bunch of branches on the green plant."
}
```

---

## Metadata  

The dataset includes metadata for each `uid`, sourced from:

```
$HOME/code/Bongard-OpenWorld/assets/data/bongard-ow/bongard_ow.json
```

### Metadata Fields  

- **`commonSense`**: Indicates whether solving the sample requires common sense reasoning (`0` for no, `1` for yes).  
- **`concept`**: A concise description of the concept (e.g., `bunch branches green plant`).  
- **`caption`**: A human-readable description of the concept (e.g., `A bunch of branches on the green plant.`).

---

## Usage  

### Loading the Dataset  

The JSON file can be loaded using Python’s `json` module:

```python
import json

# Load the dataset
with open("bongard_all_blocks.json", "r") as f:
    dataset = json.load(f)

# Iterate through samples
for sample in dataset:
    print(sample["test_id"], sample["concept"])
```

### Evaluation  

For each test case:  
1. The query (`testimage`) belongs to either `cat_1` or `cat_2` as indicated in the `testfiles.category` field.  
2. Use the `commonSense`, `concept`, and `caption` fields to incorporate reasoning beyond visual features if necessary.

---

## Notes  

- **Consistency**: Each folder (`uid`) contains 7 positive and 7 negative images, ensuring balanced test samples.  
- **Scalability**: The JSON structure is flat and designed for easy integration with machine learning pipelines.  
- **Metadata**: Metadata enriches the dataset, making it suitable for more advanced reasoning tasks.  

---

## Acknowledgments  

The Bongard OpenWorld Dataset is a rich resource for visual reasoning, inspired by classic Bongard problems. Its integration of visual and conceptual challenges enables research into robust reasoning algorithms.

---

## Extra:
Llama dataset stored at home/.llama/checkpoints/