# $HOME/code/NS-Reasoner/models_natural/winoground_eval_direct_image.py

import importlib
import json
import re # Added for JSON parsing
from pathlib import Path
from tqdm import tqdm
import pandas as pd # Added for Excel output

from utils.llm_single import llm_inference_text
from prompts.natural.winoground import mm_text_score_prompt, mm_image_score_prompt
import PIL.Image

def load_dataset_module(dataset_name):
    try:
        # Assuming 'dataset' is a package relative to the project root
        module = importlib.import_module(f"dataset.{dataset_name}")
        return module
    except ImportError:
        raise ValueError(f"Dataset module '{dataset_name}' not found.")

def generate_single_img_visual_analysis(user_prompt, model, temp, max_tokens):
    """
    Sends a request to the LLM API based on the given prompt.

    Args:
        user_prompt (str): The text prompt describing the task.
        model (str): The model to use for the analysis.
        temp (float): Temperature for generation.
        max_tokens (int): Max tokens for generation.

    Returns:
        str: The raw response string from the LLM API.
    """
    try:
        response = llm_inference_text(model_name=model, user_prompt=user_prompt, system_prompt=None, temp=temp, max_tokens=max_tokens)
        # Make the API request
        return response
    except Exception as e:
        print(f"An unexpected error occurred during the API request: {e}")
        raise

# --- NEW FUNCTION (similar to vc_single_extract_winoground.py) ---
from typing import Optional

def parse_llm_response_to_json(response_content: Optional[str]) -> Optional[dict]:
    """
    Parses the LLM response string (expected to be JSON) into a dictionary.
    Handles potential formatting issues like markdown code blocks and surrounding text.
    Returns None if parsing fails or content is None.
    """
    if response_content is None:
        print("Warning: Received None content to parse.")
        return None
    try:
        # Basic cleaning: remove markdown code block fences
        cleaned_content = re.sub(r'^```json\s*', '', response_content.strip(), flags=re.IGNORECASE)
        cleaned_content = re.sub(r'\s*```$', '', cleaned_content)
        cleaned_content = cleaned_content.strip()

        # Find the start and end of the JSON object/array
        json_start = cleaned_content.find('{')
        json_end = cleaned_content.rfind('}') + 1
        if json_start == -1 or json_end == 0:
            # Try finding array boundaries if object fails (though we expect dict here)
            json_start = cleaned_content.find('[')
            json_end = cleaned_content.rfind(']') + 1
            if json_start == -1 or json_end == 0:
                print(f"Warning: Could not find JSON object or array boundaries in response.")
                print(f"--- Response content received ---\n{response_content}\n--- End Response ---")
                return None

        json_str = cleaned_content[json_start:json_end]

        # Parse the cleaned string into JSON
        parsed_data = json.loads(json_str)
        if not isinstance(parsed_data, dict):
            print(f"Warning: Parsed data is not a dictionary.")
            print(f"--- Parsed Data ---\n{parsed_data}\n--- End Parsed Data ---")
            return None # Expecting a dictionary based on prompt description
        return parsed_data
    except json.JSONDecodeError as e:
        print(f"Error decoding JSON from LLM response: {e}")
        print(f"--- Response content received ---\n{response_content}\n--- End Response ---")
        return None
    except Exception as e:
        print(f"Unexpected error parsing LLM response: {e}")
        print(f"--- Response content received ---\n{response_content}\n--- End Response ---")
        return None

# Main execution
# Run as Module: python -m models_natural.winoground_deductive_eval
if __name__ == "__main__":
    # --- Configuration ---
    folder = 'winoground_direct' # Suggest a new output folder name
    base_output_dir = Path(f"$HOME/output/{folder}")
    metadata_path = Path("$HOME/dataset/winoground/metadata.jsonl")
    image_base_path = Path("$HOME/dataset/winoground/images")
    output_excel_path = base_output_dir / "scores_winoground.xlsx"
    model = "gemini-2.0-flash-exp" # Or your preferred MULTIMODAL model
    temperature = 0.0
    max_tokens = 3000 # Adjusted, scoring might need fewer tokens than description
    # --- End Configuration ---

    print(f"Starting Winoground Direct Image Evaluation.")
    print(f"Using MULTIMODAL model: {model}")
    print(f"Reading metadata from: {metadata_path}")
    print(f"Reading images from: {image_base_path}")
    print(f"Saving results to: {output_excel_path}")

    # Ensure output directory exists
    base_output_dir.mkdir(parents=True, exist_ok=True)

    all_results = []
    processed_ids = set()

    # Optional: Load existing results to avoid reprocessing
    if output_excel_path.exists():
        try:
            print(f"Loading existing results from {output_excel_path}...")
            existing_df = pd.read_excel(output_excel_path)
            # Convert potentially problematic columns to string before storing in dict
            for col in ['text_response_0', 'text_response_1', 'image_response_0', 'image_response_1']:
                if col in existing_df.columns:
                    existing_df[col] = existing_df[col].astype(str)
            all_results = existing_df.to_dict('records')
            processed_ids = set(existing_df['id'])
            print(f"Loaded {len(processed_ids)} existing results.")
        except Exception as e:
            print(f"Warning: Could not load or parse existing results file: {e}. Starting fresh.")
            all_results = []
            processed_ids = set()

    # Read the metadata file
    if not metadata_path.exists():
        print(f"Error: Metadata file not found at {metadata_path}")
        exit()
    if not image_base_path.exists():
        print(f"Error: Image base directory not found at {image_base_path}")
        exit()

    try:
        with open(metadata_path, "r") as f:
            metadata_lines = f.readlines()
    except Exception as e:
        print(f"Error reading metadata file {metadata_path}: {e}")
        exit()

    print(f"Found {len(metadata_lines)} entries in metadata file.")

    for line in tqdm(metadata_lines, desc="Evaluating Winoground Entries"):
        try:
            entry_data = json.loads(line.strip())
        except json.JSONDecodeError:
            print(f"Warning: Skipping invalid JSON line: {line.strip()}")
            continue

        entry_id = entry_data.get("id")
        img0_name = entry_data.get("image_0")
        img1_name = entry_data.get("image_1")
        caption_0 = entry_data.get("caption_0")
        caption_1 = entry_data.get("caption_1")

        if entry_id is None or img0_name is None or img1_name is None or caption_0 is None or caption_1 is None:
            print(f"Warning: Skipping entry due to missing id, image names, or captions: {entry_data.get('id', 'N/A')}")
            continue

        # Skip if already processed
        if entry_id in processed_ids:
            continue

        print(f"\nProcessing ID: {entry_id}")

        # Construct full image paths
        img0_path = image_base_path / f"{img0_name}.png"
        img1_path = image_base_path / f"{img1_name}.png"

        # Check if image files exist before proceeding
        if not img0_path.exists():
            print(f"Warning: Skipping ID {entry_id}: Image file not found at {img0_path}")
            continue
        if not img1_path.exists():
            print(f"Warning: Skipping ID {entry_id}: Image file not found at {img1_path}")
            continue

        # Define the expected categories
        cat_0 = "cat_0"
        cat_1 = "cat_1"

        # --- 1. Calculate Text Score (using direct images) ---
        print(f"  Calculating Text Score for ID: {entry_id}")
        text_score = 0
        text_response_0_raw = None
        text_response_1_raw = None
        text_response_0_parsed = None
        text_response_1_parsed = None

        try:
            # Case 0: Image 0 vs Captions 0/1
            text_prompt_0 = mm_text_score_prompt(PIL.Image.open(img0_path), caption_0, caption_1)
            text_response_0_raw = generate_single_img_visual_analysis(text_prompt_0, model, temperature, max_tokens)
            text_response_0_parsed = parse_llm_response_to_json(text_response_0_raw)

            # Case 1: Image 1 description vs Captions 0/1
            text_prompt_1 = mm_text_score_prompt(PIL.Image.open(img1_path), caption_0, caption_1) # Pass description as JSON string
            text_response_1_raw = generate_single_img_visual_analysis(text_prompt_1, model, temperature, max_tokens)
            text_response_1_parsed = parse_llm_response_to_json(text_response_1_raw)

            # Check results and calculate score
            if text_response_0_parsed and text_response_1_parsed:
                cat0_match = text_response_0_parsed.get("category") == cat_0
                cat1_match = text_response_1_parsed.get("category") == cat_1
                if cat0_match and cat1_match:
                    text_score = 1
                print(f"    Text Score Calculation: Img0 -> {text_response_0_parsed.get('category')} (expected {cat_0}), Img1 -> {text_response_1_parsed.get('category')} (expected {cat_1}) => Score: {text_score}")
            else:
                print(f"    Warning: Could not parse one or both text score responses for ID {entry_id}.")

        except Exception as e:
            print(f"  Error calculating Text Score for ID {entry_id}: {e}")
            # Continue to image score calculation, but text score remains 0

        # --- 2. Calculate Image Score (using direct images) ---
        print(f"  Calculating Image Score for ID: {entry_id}")
        image_score = 0
        image_response_0_raw = None
        image_response_1_raw = None
        image_response_0_parsed = None
        image_response_1_parsed = None

        try:
            # Case 0: Caption 0 vs Image 0/1
            # Case 0: Caption 0 vs Image 0/1 descriptions
            image_prompt_0 = mm_image_score_prompt(caption_0, PIL.Image.open(img0_path), PIL.Image.open(img1_path))
            image_response_0_raw = generate_single_img_visual_analysis(image_prompt_0, model, temperature, max_tokens)
            image_response_0_parsed = parse_llm_response_to_json(image_response_0_raw)

            # Case 1: Caption 1 vs Image 0/1 descriptions
            image_prompt_1 = mm_image_score_prompt(caption_1, PIL.Image.open(img0_path), PIL.Image.open(img1_path))
            image_response_1_raw = generate_single_img_visual_analysis(image_prompt_1, model, temperature, max_tokens)
            image_response_1_parsed = parse_llm_response_to_json(image_response_1_raw)

            # Check results and calculate score
            if image_response_0_parsed and image_response_1_parsed:
                # IMPORTANT: Check if LLM associates caption_0 with img_0 (cat_0) and caption_1 with img_1 (cat_1)
                cat0_match = image_response_0_parsed.get("category") == cat_0 # Check if response for prompt_0 matches cat_0
                cat1_match = image_response_1_parsed.get("category") == cat_1 # Check if response for prompt_1 matches cat_1
                if cat0_match and cat1_match:
                    image_score = 1
                print(f"    Image Score Calculation: Cap0 -> {image_response_0_parsed.get('category')} (expected {cat_0}), Cap1 -> {image_response_1_parsed.get('category')} (expected {cat_1}) => Score: {image_score}")
            else:
                # This is expected if multi-image is not implemented
                if image_response_0_raw is not None or image_response_1_raw is not None:
                    print(f"    Warning: Could not parse one or both image score responses for ID {entry_id}.")
                    if image_response_0_raw: print(f"      Raw Img Resp 0: {image_response_0_raw[:100]}...")
                    if image_response_1_raw: print(f"      Raw Img Resp 1: {image_response_1_raw[:100]}...")
                # else: # If raw responses are None due to unimplemented function
                    # print(f"    Skipping image score calculation due to unimplemented multi-image function.")


        except Exception as e:
            print(f"  Error calculating Image Score for ID {entry_id}: {e}")
            # Image score remains 0

        # --- 3. Calculate Group Score ---
        group_score = 1 if text_score == 1 and image_score == 1 else 0
        print(f"  Group Score for ID {entry_id}: {group_score}")

        # --- 4. Store Results ---
        # Store raw responses if parsing failed, otherwise store parsed dict (converted to str for Excel safety)
        result_entry = {
            "id": entry_id,
            "caption_0": caption_0,
            "caption_1": caption_1,
            "image_0": img0_name,
            "image_1": img1_name,
            "tag": entry_data.get("tag"),
            "secondary_tag": entry_data.get("secondary_tag"),
            "num_main_preds": entry_data.get("num_main_preds"),
            "collapsed_tag": entry_data.get("collapsed_tag"),
            "text_response_0": json.dumps(text_response_0_parsed) if text_response_0_parsed else text_response_0_raw,
            "text_response_1": json.dumps(text_response_1_parsed) if text_response_1_parsed else text_response_1_raw,
            "text_score": text_score,
            "image_response_0": json.dumps(image_response_0_parsed) if image_response_0_parsed else image_response_0_raw,
            "image_response_1": json.dumps(image_response_1_parsed) if image_response_1_parsed else image_response_1_raw,
            "image_score": image_score,
            "group_score": group_score,
            "model": model
        }
        all_results.append(result_entry)
        processed_ids.add(entry_id)

        # --- 5. Save Intermediate Results to Excel ---
        try:
            temp_df = pd.DataFrame(all_results)
            # Define expected columns
            cols = [
                "id", "caption_0", "caption_1", "image_0", "image_1", "tag",
                "secondary_tag", "num_main_preds", "collapsed_tag",
                "text_response_0", "text_response_1", "text_score",
                "image_response_0", "image_response_1", "image_score",
                "group_score", "model"
            ]
            # Add any missing columns and fill with None before reordering
            for col in cols:
                if col not in temp_df.columns:
                    temp_df[col] = None
            temp_df = temp_df[cols] # Reorder/select columns

            temp_df.to_excel(output_excel_path, index=False)
        except Exception as e:
            print(f"  Warning: Failed to save intermediate results to Excel: {e}")


    print("\nWinoground Direct Image Evaluation Finished.")
    print(f"Processed {len(all_results)} new entries.")

    # Final save
    try:
        final_df = pd.DataFrame(all_results)
        # Define expected columns again for final save
        cols = [
            "id", "caption_0", "caption_1", "image_0", "image_1", "tag",
            "secondary_tag", "num_main_preds", "collapsed_tag",
            "text_response_0", "text_response_1", "text_score",
            "image_response_0", "image_response_1", "image_score",
            "group_score", "model"
        ]
        for col in cols:
            if col not in final_df.columns:
                final_df[col] = None
        final_df = final_df[cols]

        final_df.to_excel(output_excel_path, index=False)
        print(f"Final results saved successfully to {output_excel_path}")
    except Exception as e:
        print(f"Error saving final results to Excel: {e}")