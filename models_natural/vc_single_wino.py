# $HOME/code/NS-Reasoner/models_natural/winoground_eval.py

import importlib
import json
import re
import os
from pathlib import Path
from tqdm import tqdm
import pandas as pd
import logging # Added for better logging

from utils.llm_single import llm_inference_text
from prompts.natural.winoground import text_score_prompt, image_score_prompt

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# --- Helper Functions (Keep as they are) ---
def load_dataset_module(dataset_name):
    # ... (keep existing implementation)
    try:
        # Assuming 'dataset' is a package relative to the project root
        module = importlib.import_module(f"dataset.{dataset_name}")
        return module
    except ImportError:
        raise ValueError(f"Dataset module '{dataset_name}' not found.")

from typing import Optional

def generate_single_img_visual_analysis(user_prompt, model, temp, max_tokens, num_ctx: Optional[int] = None):
    # ... (keep existing implementation)
    try:
        response = llm_inference_text(model_name=model, user_prompt=user_prompt, system_prompt=None, temp=temp, max_tokens=max_tokens, num_ctx=num_ctx)
        return response
    except Exception as e:
        logging.error(f"An unexpected error occurred during the API request: {e}")
        raise

from typing import Optional

def parse_llm_response_to_json(response_content: Optional[str]) -> Optional[dict]:
    # ... (keep existing implementation, maybe replace prints with logging.warning/error)
    if response_content is None:
        logging.warning("Received None content to parse.")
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
            json_start = cleaned_content.find('[')
            json_end = cleaned_content.rfind(']') + 1
            if json_start == -1 or json_end == 0:
                logging.warning(f"Could not find JSON object or array boundaries in response.")
                logging.debug(f"--- Response content received ---\n{response_content}\n--- End Response ---")
                return None

        json_str = cleaned_content[json_start:json_end]

        # Parse the cleaned string into JSON
        parsed_data = json.loads(json_str)
        if not isinstance(parsed_data, dict):
            logging.warning(f"Parsed data is not a dictionary.")
            logging.debug(f"--- Parsed Data ---\n{parsed_data}\n--- End Parsed Data ---")
            return None
        return parsed_data
    except json.JSONDecodeError as e:
        logging.error(f"Error decoding JSON from LLM response: {e}")
        logging.debug(f"--- Response content received ---\n{response_content}\n--- End Response ---")
        return None
    except Exception as e:
        logging.error(f"Unexpected error parsing LLM response: {e}")
        logging.debug(f"--- Response content received ---\n{response_content}\n--- End Response ---")
        return None

# --- Main Evaluation Function ---
def run_winoground_evaluation(
    base_dir: str,
    output_excel_path: str,
    model: str,
    temperature: float = 0.0,
    max_tokens: int = 3000,
    resume: bool = True, # Added option to control resuming
    num_ctx: int = None 
    ):
    """
    Runs the Winoground evaluation process using pre-generated image descriptions.

    Args:
        base_dir (str): Base directory where description.json files are located (e.g., '/path/to/output/winoground_xyz/output').
        output_excel_path (str): Path to save the final evaluation results Excel file.
        model (str): The LLM model to use for scoring.
        temperature (float): Temperature for LLM generation. Defaults to 0.0.
        max_tokens (int): Max tokens for LLM generation. Defaults to 3000.
        resume (bool): Whether to load existing results and resume. Defaults to True.
    """

    input_base_path = Path(os.path.join(base_dir,"output"))
    output_excel_file = Path(os.path.join(base_dir, model, output_excel_path))

    logging.info("Starting Winoground Evaluation.")
    logging.info(f"Using model: {model}")
    logging.info(f"Reading descriptions from: {input_base_path}")
    logging.info(f"Saving results to: {output_excel_file}")
    logging.info(f"Temperature: {temperature}, Max Tokens: {max_tokens}")
    logging.info(f"Resume enabled: {resume}")

    # Ensure output directory exists for the Excel file
    output_excel_file.parent.mkdir(parents=True, exist_ok=True)

    all_results = []
    processed_ids = set()

    # Optional: Load existing results to avoid reprocessing
    if resume and output_excel_file.exists():
        try:
            logging.info(f"Loading existing results from {output_excel_file}...")
            existing_df = pd.read_excel(output_excel_file)
            # Convert potentially problematic columns to string before storing in dict
            for col in ['text_response_0', 'text_response_1', 'image_response_0', 'image_response_1']:
                if col in existing_df.columns:
                    existing_df[col] = existing_df[col].astype(str) # Convert to string for safety
            all_results = existing_df.to_dict('records')
            processed_ids = set(existing_df['id'])
            logging.info(f"Loaded {len(processed_ids)} existing results.")
        except Exception as e:
            logging.warning(f"Could not load or parse existing results file: {e}. Starting fresh.")
            all_results = []
            processed_ids = set()
    elif not resume:
        logging.info("Resume is disabled. Starting fresh.")
        all_results = []
        processed_ids = set()


    # Iterate through the ID directories created by the previous script
    try:
        id_dirs = sorted([d for d in input_base_path.iterdir() if d.is_dir() and d.name.isdigit()], key=lambda p: int(p.name))
    except FileNotFoundError:
        logging.error(f"Input directory not found: {input_base_path}")
        return # Exit the function if input dir doesn't exist

    if not id_dirs:
        logging.error(f"No ID subdirectories found in {input_base_path}. Ensure descriptions were generated correctly.")
        return

    logging.info(f"Found {len(id_dirs)} potential entries to evaluate.")

    newly_saved_count_in_run = 0 # Track saves within this specific run

    for entry_dir in tqdm(id_dirs, desc="Evaluating Winoground Entries"):
        entry_id_str = entry_dir.name
        try:
            entry_id = int(entry_id_str)
        except ValueError:
            logging.warning(f"Skipping directory with non-integer name: {entry_dir}")
            continue

        # Skip if already processed in a previous run (or this run)
        if entry_id in processed_ids:
            continue

        desc_file_path = entry_dir / "description.json"

        if not desc_file_path.exists():
            logging.warning(f"Skipping ID {entry_id}: description.json not found in {entry_dir}")
            continue

        logging.info(f"Processing ID: {entry_id}")

        try:
            with open(desc_file_path, "r") as f:
                entry_data = json.load(f)
        except json.JSONDecodeError:
            logging.warning(f"Skipping ID {entry_id}: Could not decode JSON from {desc_file_path}")
            continue
        except Exception as e:
            logging.warning(f"Skipping ID {entry_id}: Error reading {desc_file_path}: {e}")
            continue

        # Extract required data
        caption_0 = entry_data.get("caption_0")
        caption_1 = entry_data.get("caption_1")
        img0_desc = entry_data.get("image_0_description")
        img1_desc = entry_data.get("image_1_description")

        if not all([caption_0, caption_1, img0_desc, img1_desc]):
            logging.warning(f"Skipping ID {entry_id}: Missing required data (captions or descriptions) in {desc_file_path}")
            continue

        cat_0 = "cat_0"
        cat_1 = "cat_1"
        text_score = -1
        image_score = -1
        group_score = -1
        text_parsing_successful = False
        image_parsing_successful = False
        text_response_0_raw, text_response_1_raw = None, None
        text_response_0_parsed, text_response_1_parsed = None, None
        image_response_0_raw, image_response_1_raw = None, None
        image_response_0_parsed, image_response_1_parsed = None, None

        # --- 1. Calculate Text Score ---
        logging.debug(f"  Calculating Text Score for ID: {entry_id}")
        try:
            text_prompt_0 = text_score_prompt(json.dumps(img0_desc), caption_0, caption_1)
            text_response_0_raw = generate_single_img_visual_analysis(text_prompt_0, model, temperature, max_tokens, num_ctx)
            text_response_0_parsed = parse_llm_response_to_json(text_response_0_raw)

            text_prompt_1 = text_score_prompt(json.dumps(img1_desc), caption_0, caption_1)
            text_response_1_raw = generate_single_img_visual_analysis(text_prompt_1, model, temperature, max_tokens, num_ctx)
            text_response_1_parsed = parse_llm_response_to_json(text_response_1_raw)

            if text_response_0_parsed and text_response_1_parsed:
                text_parsing_successful = True
                cat0_match = text_response_0_parsed.get("category") == cat_0
                cat1_match = text_response_1_parsed.get("category") == cat_1
                text_score = 1 if cat0_match and cat1_match else 0
                logging.info(f"    Text Score Calculation: Img0 -> {text_response_0_parsed.get('category')} (exp {cat_0}), Img1 -> {text_response_1_parsed.get('category')} (exp {cat_1}) => Score: {text_score}")
            else:
                logging.warning(f"    Could not parse one or both text score responses for ID {entry_id}. Text score remains {text_score}.")

        except Exception as e:
            logging.error(f"  Error calculating Text Score for ID {entry_id}: {e}")

        # --- 2. Calculate Image Score ---
        logging.debug(f"  Calculating Image Score for ID: {entry_id}")
        try:
            image_prompt_0 = image_score_prompt(caption_0, json.dumps(img0_desc), json.dumps(img1_desc))
            image_response_0_raw = generate_single_img_visual_analysis(image_prompt_0, model, temperature, max_tokens, num_ctx)
            image_response_0_parsed = parse_llm_response_to_json(image_response_0_raw)

            image_prompt_1 = image_score_prompt(caption_1, json.dumps(img0_desc), json.dumps(img1_desc))
            image_response_1_raw = generate_single_img_visual_analysis(image_prompt_1, model, temperature, max_tokens, num_ctx)
            image_response_1_parsed = parse_llm_response_to_json(image_response_1_raw)

            if image_response_0_parsed and image_response_1_parsed:
                image_parsing_successful = True
                cat0_match = image_response_0_parsed.get("category") == cat_0
                cat1_match = image_response_1_parsed.get("category") == cat_1
                image_score = 1 if cat0_match and cat1_match else 0
                logging.info(f"    Image Score Calculation: Cap0 -> {image_response_0_parsed.get('category')} (exp {cat_0}), Cap1 -> {image_response_1_parsed.get('category')} (exp {cat_1}) => Score: {image_score}")
            else:
                logging.warning(f"    Could not parse one or both image score responses for ID {entry_id}. Image score remains {image_score}.")

        except Exception as e:
            logging.error(f"  Error calculating Image Score for ID {entry_id}: {e}")

        # --- 3. Calculate Group Score ---
        if text_score != -1 and image_score != -1:
            group_score = 1 if text_score == 1 and image_score == 1 else 0
        logging.info(f"  Group Score for ID {entry_id}: {group_score}")

        # --- 4. Store Results ONLY IF PARSING SUCCEEDED for BOTH scores ---
        if text_parsing_successful and image_parsing_successful:
            result_entry = {
                "id": entry_id,
                "caption_0": caption_0,
                "caption_1": caption_1,
                "image_0": entry_data.get("image_0"),
                "image_1": entry_data.get("image_1"),
                "tag": entry_data.get("tag"),
                "secondary_tag": entry_data.get("secondary_tag"),
                "num_main_preds": entry_data.get("num_main_preds"),
                "collapsed_tag": entry_data.get("collapsed_tag"),
                "text_response_0": json.dumps(text_response_0_parsed),
                "text_response_1": json.dumps(text_response_1_parsed),
                "text_score": text_score,
                "image_response_0": json.dumps(image_response_0_parsed),
                "image_response_1": json.dumps(image_response_1_parsed),
                "image_score": image_score,
                "group_score": group_score,
                "model": model
            }
            all_results.append(result_entry)
            processed_ids.add(entry_id) # Mark as processed only if saved
            newly_saved_count_in_run += 1
            logging.info(f"  Successfully processed and parsed ID {entry_id}. Storing results.")

            # --- 5. Save Intermediate Results to Excel ---
            try:
                temp_df = pd.DataFrame(all_results)
                cols = [
                    "id", "caption_0", "caption_1", "image_0", "image_1", "tag",
                    "secondary_tag", "num_main_preds", "collapsed_tag",
                    "text_response_0", "text_response_1", "text_score",
                    "image_response_0", "image_response_1", "image_score",
                    "group_score", "model"
                ]
                for col in cols:
                    if col not in temp_df.columns:
                        temp_df[col] = None
                temp_df = temp_df[cols]
                temp_df.to_excel(output_excel_file, index=False)
            except Exception as e:
                logging.warning(f"  Failed to save intermediate results to Excel: {e}")
        else:
            logging.warning(f"  Skipping saving ID {entry_id} to Excel due to parsing failure in text or image scores.")
            # Optionally log raw responses for debugging failed entries
            # error_log_path = output_excel_file.parent / "parsing_errors.log"
            # with open(error_log_path, "a") as log_file: ...


    logging.info("\nWinoground Evaluation Finished.")
    logging.info(f"Successfully processed and saved {newly_saved_count_in_run} new entries in this run.")
    logging.info(f"Total entries in results file: {len(all_results)}.")

    # Final save (redundant if intermediate saving works, but good practice)
    if all_results:
        try:
            final_df = pd.DataFrame(all_results)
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
            final_df.to_excel(output_excel_file, index=False)
            logging.info(f"Final results saved successfully to {output_excel_file}")
        except Exception as e:
            logging.error(f"Error saving final results to Excel: {e}")
    else:
        logging.info("No new results were successfully processed and parsed to save in this run.")