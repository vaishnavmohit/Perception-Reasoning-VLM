import importlib
import json
import re # Added for JSON parsing
from pathlib import Path
from tqdm import tqdm
import pandas as pd # Added for Excel output

from utils.llm_single import llm_inference_text
from prompts.natural.winoground import text_score_prompt, image_score_prompt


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
# Run as Module: Execute the script using the -m flag, specifying the module path relative to the root directory
# python -m models_natural.winoground_eval
if __name__ == "__main__":
    # --- Configuration ---
    # Base directory where vc_single_extract_winoground.py saved its output
    # $HOME/output/winoground_25activity/scores_winoground.xlsx
    folder = 'winoground_25activity' # 'activity_t1'
    base_dir = Path(f"$HOME/output/{folder}") # output_winoground/{folder}")
    input_base_dir = base_dir / "output"
    # Where to save the final evaluation results
    output_excel_path = base_dir / "scores_winoground.xlsx"
    model = "gemini-2.0-flash-exp" # Or your preferred model
    temperature = 0.
    max_tokens = 3000 # Reduced max_tokens as score prompts might need less
    # --- End Configuration ---

    print(f"Starting Winoground Evaluation.")
    print(f"Using model: {model}")
    print(f"Reading descriptions from: {input_base_dir}")
    print(f"Saving results to: {output_excel_path}")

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
                    existing_df[col] = existing_df[col].astype(str) # Convert to string for safety
            all_results = existing_df.to_dict('records')
            processed_ids = set(existing_df['id'])
            print(f"Loaded {len(processed_ids)} existing results.")
        except Exception as e:
            print(f"Warning: Could not load or parse existing results file: {e}. Starting fresh.")
            all_results = []
            processed_ids = set()


    # Iterate through the ID directories created by the previous script
    id_dirs = sorted([d for d in input_base_dir.iterdir() if d.is_dir() and d.name.isdigit()], key=lambda p: int(p.name))

    if not id_dirs:
        print(f"Error: No ID subdirectories found in {input_base_dir}. Did vc_single_extract_winoground.py run correctly?")
        exit()

    print(f"Found {len(id_dirs)} potential entries to evaluate.")

    for entry_dir in tqdm(id_dirs, desc="Evaluating Winoground Entries"):
        entry_id_str = entry_dir.name
        try:
            entry_id = int(entry_id_str)
        except ValueError:
            print(f"Warning: Skipping directory with non-integer name: {entry_dir}")
            continue

        # Skip if already processed
        if entry_id in processed_ids:
            # print(f"Skipping ID {entry_id}: Already processed.")
            continue

        desc_file_path = entry_dir / "description.json"

        if not desc_file_path.exists():
            print(f"Warning: Skipping ID {entry_id}: description.json not found in {entry_dir}")
            continue

        print(f"\nProcessing ID: {entry_id}")

        try:
            with open(desc_file_path, "r") as f:
                entry_data = json.load(f)
        except json.JSONDecodeError:
            print(f"Warning: Skipping ID {entry_id}: Could not decode JSON from {desc_file_path}")
            continue
        except Exception as e:
            print(f"Warning: Skipping ID {entry_id}: Error reading {desc_file_path}: {e}")
            continue

        # Extract required data
        caption_0 = entry_data.get("caption_0")
        caption_1 = entry_data.get("caption_1")
        img0_desc = entry_data.get("image_0_description") # Description generated by previous script
        img1_desc = entry_data.get("image_1_description") # Description generated by previous script

        if not all([caption_0, caption_1, img0_desc, img1_desc]):
            print(f"Warning: Skipping ID {entry_id}: Missing required data (captions or descriptions) in {desc_file_path}")
            continue

        # Define the expected categories
        cat_0 = "cat_0"
        cat_1 = "cat_1"

        # --- Initialize scores to -1 to indicate 'not calculated' or 'error' ---
        text_score = -1
        image_score = -1
        group_score = -1
        # ---

        # --- Flags to track successful parsing ---
        text_parsing_successful = False
        image_parsing_successful = False
        # ---

        text_response_0_raw = None
        text_response_1_raw = None
        text_response_0_parsed = None
        text_response_1_parsed = None
        image_response_0_raw = None
        image_response_1_raw = None
        image_response_0_parsed = None
        image_response_1_parsed = None

        # --- 1. Calculate Text Score ---
        print(f"  Calculating Text Score for ID: {entry_id}")
        try:
            # Case 0: Image 0 description vs Captions 0/1
            text_prompt_0 = text_score_prompt(json.dumps(img0_desc), caption_0, caption_1) # Pass description as JSON string
            text_response_0_raw = generate_single_img_visual_analysis(text_prompt_0, model, temperature, max_tokens)
            text_response_0_parsed = parse_llm_response_to_json(text_response_0_raw)

            # Case 1: Image 1 description vs Captions 0/1
            text_prompt_1 = text_score_prompt(json.dumps(img1_desc), caption_0, caption_1) # Pass description as JSON string
            text_response_1_raw = generate_single_img_visual_analysis(text_prompt_1, model, temperature, max_tokens)
            text_response_1_parsed = parse_llm_response_to_json(text_response_1_raw)

            # Check results and calculate score
            if text_response_0_parsed and text_response_1_parsed:
                text_parsing_successful = True # Set flag on successful parsing
                cat0_match = text_response_0_parsed.get("category") == cat_0
                cat1_match = text_response_1_parsed.get("category") == cat_1
                if cat0_match and cat1_match:
                    text_score = 1
                else:
                    text_score = 0 # Explicitly set to 0 if conditions not met but parsing succeeded
                print(f"    Text Score Calculation: Img0 -> {text_response_0_parsed.get('category')} (expected {cat_0}), Img1 -> {text_response_1_parsed.get('category')} (expected {cat_1}) => Score: {text_score}")
            else:
                print(f"    Warning: Could not parse one or both text score responses for ID {entry_id}. Text score remains {text_score}.")
                # text_score remains -1, text_parsing_successful remains False

        except Exception as e:
            print(f"  Error calculating Text Score for ID {entry_id}: {e}")
            # text_score remains -1, text_parsing_successful remains False

        # --- 2. Calculate Image Score ---
        print(f"  Calculating Image Score for ID: {entry_id}")
        try:
            # Case 0: Caption 0 vs Image 0/1 descriptions
            image_prompt_0 = image_score_prompt(caption_0, json.dumps(img0_desc), json.dumps(img1_desc))
            image_response_0_raw = generate_single_img_visual_analysis(image_prompt_0, model, temperature, max_tokens)
            image_response_0_parsed = parse_llm_response_to_json(image_response_0_raw)

            # Case 1: Caption 1 vs Image 0/1 descriptions
            image_prompt_1 = image_score_prompt(caption_1, json.dumps(img0_desc), json.dumps(img1_desc))
            image_response_1_raw = generate_single_img_visual_analysis(image_prompt_1, model, temperature, max_tokens)
            image_response_1_parsed = parse_llm_response_to_json(image_response_1_raw)

            # Check results and calculate score
            if image_response_0_parsed and image_response_1_parsed:
                image_parsing_successful = True # Set flag on successful parsing
                # IMPORTANT: Check if LLM associates caption_0 with img_0 (cat_0) and caption_1 with img_1 (cat_1)
                cat0_match = image_response_0_parsed.get("category") == cat_0 # Check if response for prompt_0 matches cat_0
                cat1_match = image_response_1_parsed.get("category") == cat_1 # Check if response for prompt_1 matches cat_1
                if cat0_match and cat1_match:
                    image_score = 1
                else:
                    image_score = 0 # Explicitly set to 0 if conditions not met but parsing succeeded
                print(f"    Image Score Calculation: Cap0 -> {image_response_0_parsed.get('category')} (expected {cat_0}), Cap1 -> {image_response_1_parsed.get('category')} (expected {cat_1}) => Score: {image_score}")
            else:
                print(f"    Warning: Could not parse one or both image score responses for ID {entry_id}. Image score remains {image_score}.")
                # image_score remains -1, image_parsing_successful remains False

        except Exception as e:
            print(f"  Error calculating Image Score for ID {entry_id}: {e}")
            # image_score remains -1, image_parsing_successful remains False

        # --- 3. Calculate Group Score ---
        # Only calculate if both scores were successfully calculated (i.e., not -1)
        if text_score != -1 and image_score != -1:
            group_score = 1 if text_score == 1 and image_score == 1 else 0
        # else: group_score remains -1
        print(f"  Group Score for ID {entry_id}: {group_score}")

        # --- 4. Store Results ONLY IF PARSING SUCCEEDED for BOTH scores ---
        if text_parsing_successful and image_parsing_successful:
            result_entry = {
                "id": entry_id,
                "caption_0": caption_0,
                "caption_1": caption_1,
                "image_0": entry_data.get("image_0"), # Keep original image names if needed
                "image_1": entry_data.get("image_1"),
                "tag": entry_data.get("tag"),
                "secondary_tag": entry_data.get("secondary_tag"),
                "num_main_preds": entry_data.get("num_main_preds"),
                "collapsed_tag": entry_data.get("collapsed_tag"),
                # Store parsed results (as JSON string) since parsing succeeded
                "text_response_0": json.dumps(text_response_0_parsed),
                "text_response_1": json.dumps(text_response_1_parsed),
                "text_score": text_score,
                "image_response_0": json.dumps(image_response_0_parsed),
                "image_response_1": json.dumps(image_response_1_parsed),
                "image_score": image_score,
                "group_score": group_score,
                "model": model # Record the model used for this evaluation run
            }
            all_results.append(result_entry)
            processed_ids.add(entry_id) # Mark as processed only if saved
            print(f"  Successfully processed and parsed ID {entry_id}. Storing results.")

            # --- 5. Save Intermediate Results to Excel (only if entry was added) ---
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
                # print(f"  Intermediate results saved to {output_excel_path}")
            except Exception as e:
                print(f"  Warning: Failed to save intermediate results to Excel: {e}")
        else:
            # If parsing failed for either text or image score
            print(f"  Skipping saving ID {entry_id} to Excel due to parsing failure in text or image scores.")
            # Optionally, you could save the raw responses and ID to a separate error log file here
            # error_log_path = base_dir / "parsing_errors.log"
            # with open(error_log_path, "a") as log_file:
            #     log_file.write(f"ID: {entry_id}\n")
            #     log_file.write(f"Text Parsing Success: {text_parsing_successful}\n")
            #     log_file.write(f"Image Parsing Success: {image_parsing_successful}\n")
            #     log_file.write(f"Raw Text Resp 0: {text_response_0_raw}\n")
            #     log_file.write(f"Raw Text Resp 1: {text_response_1_raw}\n")
            #     log_file.write(f"Raw Image Resp 0: {image_response_0_raw}\n")
            #     log_file.write(f"Raw Image Resp 1: {image_response_1_raw}\n")
            #     log_file.write("---\n")


    print("\nWinoground Evaluation Finished.")
    # Calculate how many new entries were actually processed *and saved* in this run
    initial_processed_count = len(processed_ids) - len(all_results) if output_excel_path.exists() else 0
    newly_saved_count = len(all_results) - initial_processed_count
    print(f"Successfully processed and saved {newly_saved_count} new entries in this run.")
    print(f"Total entries in results file: {len(all_results)}.")


    # Final save (important to ensure the last batch is saved)
    if all_results: # Only save if there are results to save
        try:
            final_df = pd.DataFrame(all_results)
            # Ensure consistent column order again for the final save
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
    else:
        print("No new results were successfully processed and parsed to save.")

    """
    once i have run vc_single_extract_winoground.py and generated all the descriptions.json files. I want to create structure for next python file. I want to go through the Path("$HOME/output/winoground/{id}") for each id and create 2 experimental setups. in the first setup, i want text score, which should provide 2 cases, (image_0_description, caption_0 and caption_1) and (image_1_description, caption_0 and caption_1). in the second setup metric is image score which should again give 2 cases: (caption_0, image_0_description, image_1_description) and (caption_1, image_0_description, image_1_description) 
    caption_0 is the caption for image_0 so we label it as cat_0; similarly, caption_1 is the caption for image_1 so we label it as cat_1.

    here is the first case where we want to calculate text score. 
    prompt for generate_single_img_visual_analysis is obtained from text_prompt_0 = text_score_prompt(image_0_description, caption_0 and caption_1) and next text_prompt_1 = text_score_prompt(image_1_description, caption_0 and caption_1)

    generate_single_img_visual_analysis provides a json response containing 2 keys: analysis and category. We get it for both the cases when image_1 is passed and when image_0 is passed in the prompt. 

    text_response_1 = generate_single_img_visual_analysis(text_prompt_1, model, temperature, max_tokens)
    text_response_0 = generate_single_img_visual_analysis(text_prompt_0, model, temperature, max_tokens)

    text_score = 1 when text_response_1["category"] == cat_1 and text_response_0["category"] == cat_0

    Next, i want to find out image_score. Here we will repeat process wimilar to above, but instead one image and 2 captions, we will pass 2 image and 1 caption. 
    
    image_prompt_0 = image_score_prompt(caption_0, image_0_description, image_1_description) 
    image_prompt_1 = image_score_prompt(caption_1, image_0_description, image_1_description) 

    similarly, generate_single_img_visual_analysis provides a json response containing 2 keys: analysis and category. We get it for both the cases when caption_0 is passed and when caption_1 is passed in the prompt. 

    image_response_1 = generate_single_img_visual_analysis(image_prompt_1, model, temperature, max_tokens)
    image_response_0 = generate_single_img_visual_analysis(image_prompt_0, model, temperature, max_tokens)

    image_score = 1 when image_response_1["category"] == cat_1 and image_response_0["category"] == cat_0

    and at last i want to obtain the group score. 

    group_score = text_score == 1 and image_score == 1 i.e. when both are correct.

    i want to save the results obtained in the xlsx text_score_winoground.xlsx file each entry contains the following: 
    {
    "id": 0,
    "caption_0": "an old person kisses a young person",
    "caption_1": "a young person kisses an old person",
    "image_0": "ex_0_img_0",
    "image_1": "ex_0_img_1",
    "tag": "Adjective-Age",
    "secondary_tag": "",
    "num_main_preds": 1,
    "collapsed_tag": "Relation",
    "text_response_1": text_response_1,
    "text_response_0": text_response_0,
    "text_score": text_score,
    "image_response_1": image_response_1,
    "image_response_0": image_response_0,
    "image_score": image_score,
    "group_score": group_score
    }
    """