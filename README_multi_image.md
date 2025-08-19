# README: Multi-Image Visual Analysis with OpenAI API

This project automates the process of analyzing multiple images using OpenAI's API. It dynamically selects specified numbers of positive and negative samples from a dataset and processes them to extract meaningful insights based on a given prompt.

---

## Features

- **Dynamic Image Selection**: Specify the number of positive (`pos__`) and negative (`neg__`) samples to analyze.
- **Folder Structure Preservation**: Automatically navigates the folder structure and selects images for processing.
- **Flexible API Integration**: Encodes selected images to Base64 and sends them to the OpenAI API along with a custom prompt.
- **Result Storage**: Saves the API responses in Markdown format (`result.md`) in the output directory.
- **Error Handling**: Includes robust error handling for missing files or API issues.

---

## File Structure

```
project/
│
├── main.py                 # Main script to run the program
├── utils.py                # Helper functions for image encoding and file handling
├── requirements.txt        # Required Python packages
├── output/                 # Output directory for results
└── dataset/
    ├── 0000/
    │   ├── pos__0__...jpg  # Positive examples
    │   ├── neg__0__...jpg  # Negative examples
    │   └── ...
    └── ...
```

---

## Prerequisites

1. **Python Version**: Ensure Python 3.8 or later is installed.
2. **Dependencies**: Install required packages via `requirements.txt`:
   ```bash
   pip install -r requirements.txt
   ```

---

## Usage

### 1. Configure the Script

Open the `main.py` file and update the following variables:

- **Dataset Path**: Set `IMAGE_PATH` to the folder containing your images.  
  Example:
  ```python
  IMAGE_PATH = "/path/to/your/dataset/images/0000/"
  ```
  
- **Output Directory**: Set `output_dir` to where you want the results saved.  
  Example:
  ```python
  output_dir = "/path/to/output/directory/"
  ```

- **Number of Samples**: Configure the number of positive and negative samples to select.
  ```python
  NUM_POS_SAMPLES = 2
  NUM_NEG_SAMPLES = 2
  ```

### 2. Run the Script

Execute the script:
```bash
python main.py
```

### 3. Output

The processed results will be saved in the specified `output_dir` as a Markdown file (`result.md`).

---

## Example Workflow

1. **Dataset Structure**:
   ```
   /dataset/0000/
       pos__0__image.jpg
       pos__1__image.jpg
       ...
       neg__0__image.jpg
       neg__1__image.jpg
       ...
   ```

2. **Run the Script**:
   ```bash
   python main.py
   ```

3. **Output**:
   ```
   /output/0000/result.md
   ```

---

## Functions

### `select_samples(image_path, num_pos, num_neg)`

Selects the specified number of positive and negative samples from a folder.

- **Arguments**:
  - `image_path`: Path to the image folder.
  - `num_pos`: Number of positive samples to select.
  - `num_neg`: Number of negative samples to select.

- **Returns**: A list of selected image filenames.

### `generate_multi_img_visual_analysis(image_path, image_path_arr, prompt, model)`

Encodes selected images and sends them to the OpenAI API for analysis.

- **Arguments**:
  - `image_path`: Path to the image folder.
  - `image_path_arr`: List of selected image filenames.
  - `prompt`: Task description for the OpenAI API.
  - `model`: OpenAI model to use (e.g., `gpt-4`).

- **Returns**: API response containing the analysis.

---

## Customization

- Modify the **prompt** in `main.py` to define the analysis task:
  ```python
  VISUAL_CONCEPT_PROMPT = """
  Carefully examine the provided images and identify all possible visual elements. Organize the findings hierarchically.
  """
  ```

- Adjust the **OpenAI model** as needed:
  ```python
  MODEL = "gpt-4"
  ```

---

## Error Handling

1. **File Not Found**:
   - Ensure all `pos__` and `neg__` files are correctly named and located in the dataset folder.

2. **API Key Error**:
   - Confirm your OpenAI API key is correctly set in the environment variable `OPENAI_API_KEY`.

3. **Directory Creation Issue**:
   - Verify write permissions for the specified output directory.

---

## License

This project is licensed under the MIT License. 

--- 

## Contact

For questions or feedback, please contact **Mohit Vaishnav** at **mohit.vaishnav@taltech.ee**.