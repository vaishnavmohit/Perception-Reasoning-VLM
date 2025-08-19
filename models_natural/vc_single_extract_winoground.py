import importlib
import json
from pathlib import Path
import re
from tqdm import tqdm

from utils.llm_single import llm_inference_multimodal, llm_inference_text
from prompts.natural.single import visual_concept_activity_prompt
from prompts.natural.winoground import clean_json_response_prompt

def load_dataset_module(dataset_name):
    try:
        # Assuming 'dataset' is a package relative to the project root
        module = importlib.import_module(f"dataset.{dataset_name}")
        return module
    except ImportError:
        raise ValueError(f"Dataset module '{dataset_name}' not found.")

def generate_single_img_visual_analysis(image_path, prompt, model, temp, max_tokens):
    """
    Sends a request to the OpenAI API to analyze the provided images based on the given prompt.

    Args:
        image_path (str): Full path to the image file.
        prompt (str): The text prompt describing the task.
        model (str): The model to use for the analysis.
        temp (float): Temperature for generation.
        max_tokens (int): Max tokens for generation.

    Returns:
        openai.types.chat.ChatCompletion: The response object from the OpenAI API.
    """
    try:
        image_specs = llm_inference_multimodal(model_name=model, prompt=prompt, image_path=image_path, temp=temp, max_tokens=max_tokens)
        # Make the API request
        return image_specs
    except FileNotFoundError:
        print(f"Error: Image file not found at {image_path}")
        raise
    except Exception as e:
        print(f"An unexpected error occurred during the API request for {image_path}: {e}")
        raise

# --- Modified parse_llm_response_to_json (removed pdb) ---
from typing import Optional

def parse_llm_response_to_json(response_content: Optional[str], model: str, temp: float, max_tokens: int) -> Optional[dict]:
    """
    Uses an LLM to clean a potentially malformed JSON string and then parses it.
    This should be called *after* a direct json.loads attempt has failed.
    """
    if response_content is None:
        print("  Debug: parse_llm_response_to_json received None content.")
        return None
    try:
        # Use LLM to clean the JSON string
        cleaned_content = llm_inference_text(
            model_name=model,
            user_prompt=clean_json_response_prompt(response_content),
            system_prompt=None,
            temp=temp,
            max_tokens=max_tokens,
        )

        if not cleaned_content:
            print("  Warning: Cleaning LLM returned empty content.")
            return None

        # Parse the *cleaned* string into JSON
        parsed_data = json.loads(cleaned_content)
        print("  Debug: Successfully parsed JSON after LLM cleaning.")
        return parsed_data
    except json.JSONDecodeError as e:
        print(f"  Error: Still failed decoding JSON after LLM cleaning: {e}")
        return None
    except Exception as e:
        print(f"  Error: Unexpected error during LLM cleaning or parsing: {e}")
        return None

# Main execution
# Run as Module: Execute the script using the -m flag, specifying the module path relative to the root directory
# python -m models_natural.vc_single_extract_winoground
if __name__ == "__main__":
    # --- Configuration ---
    output_base_dir = Path("$HOME/output_winoground/gpt_activity/output")
    # Adjust the path relative to this script's location
    script_dir = Path(__file__).resolve().parent
    project_root = script_dir.parent # Assuming script is in 'models' folder
    metadata_path = Path("$HOME/dataset/winoground/metadata.jsonl")
    image_base_path = Path("$HOME/dataset/winoground/images") # Also creating a Path object here
    model = "gpt-4o-2024-08-06" # Example model - use your actual model
    temperature = .0
    max_tokens = 4096 # Increased tokens for potentially complex JSON cleaning
    # --- End Configuration ---

    print(f"Starting Winoground processing.")
    print(f"Using model: {model}")
    print(f"Output directory: {output_base_dir}")
    print(f"Metadata file: {metadata_path}")
    print(f"Image base path: {image_base_path}")

    if not metadata_path.exists():
        print(f"Error: Metadata file not found at {metadata_path}")
        exit()

    if not image_base_path.exists():
        print(f"Error: Image base directory not found at {image_base_path}")
        exit()

    # Ensure base output directory exists
    output_base_dir.mkdir(parents=True, exist_ok=True)

    # Prepare the prompt once
    VISUAL_CONCEPT_PROMPT = visual_concept_activity_prompt()

    try:
        # Read the metadata file line by line
        with open(metadata_path, "r") as f:
            metadata_lines = f.readlines()

        print(f"Found {len(metadata_lines)} entries in metadata file.")

        for line in tqdm(metadata_lines, desc="Processing Winoground Entries"):
            try:
                entry_data = json.loads(line.strip())
            except json.JSONDecodeError:
                print(f"Warning: Skipping invalid JSON line: {line.strip()}")
                continue

            entry_id = entry_data.get("id")
            img0_name = entry_data.get("image_0")
            img1_name = entry_data.get("image_1")

            if entry_id is None or img0_name is None or img1_name is None:
                print(f"Warning: Skipping entry due to missing id or image names: {entry_data}")
                continue

            # Create output directory for the entry
            entry_output_dir = output_base_dir / str(entry_id)
            entry_output_dir.mkdir(parents=True, exist_ok=True)

            # Define the final output JSON path
            final_json_path = entry_output_dir / "description.json"

            # Check if the final result already exists
            if final_json_path.exists():
                # print(f"Skipping ID {entry_id}: Output file {final_json_path} already exists.") # Optional: uncomment for verbose skipping
                continue

            print(f"\nProcessing ID: {entry_id}")

            # Construct full image paths (assuming .png extension)
            img0_path = image_base_path / f"{img0_name}.png"
            img1_path = image_base_path / f"{img1_name}.png"

            # --- Process image_0 ---
            print(f"  Generating description for image_0: {img0_path.name}")
            desc0_json = None
            desc0_raw = None # Initialize raw response
            try:
                # Step 1: Generate raw description
                desc0_raw = generate_single_img_visual_analysis(
                    str(img0_path), VISUAL_CONCEPT_PROMPT, model, temperature, max_tokens
                )

                if desc0_raw: # Check if generation succeeded
                    try:
                        # Step 2: Attempt direct parsing
                        # Basic cleaning before direct parse attempt
                        cleaned_direct = re.sub(r'^```json\s*', '', desc0_raw.strip(), flags=re.IGNORECASE)
                        cleaned_direct = re.sub(r'\s*```$', '', cleaned_direct).strip()
                        if cleaned_direct.startswith('{') and cleaned_direct.endswith('}'):
                            desc0_json = json.loads(cleaned_direct)
                            print(f"  Successfully parsed raw JSON for image_0 (ID: {entry_id}).")
                        else:
                            raise json.JSONDecodeError("Response not wrapped in {} after basic cleaning", cleaned_direct, 0)

                    except json.JSONDecodeError as direct_error:
                        print(f"  Direct JSON parsing failed for image_0 (ID: {entry_id}): {direct_error}. Attempting LLM cleaning...")
                        # Step 3: If direct parsing fails, use the LLM cleaning function
                        desc0_json = parse_llm_response_to_json(desc0_raw, model, temperature, max_tokens)

                        if desc0_json is None:
                            print(f"  Warning: Failed to parse JSON description even after LLM cleaning for image_0 (ID: {entry_id}). Skipping entry.")
                            # Save the raw response for debugging
                            with open(entry_output_dir / "image_0_parse_error.txt", "w") as err_file:
                                err_file.write(f"Image: {img0_path.name}\nError: Failed both direct and LLM-cleaned parsing.\nRaw Response:\n{desc0_raw}")
                            continue # Skip this entry
                        else:
                            print(f"  Successfully parsed JSON for image_0 (ID: {entry_id}) after LLM cleaning.")
                else:
                    print(f"  Warning: Received empty response from generation for image_0 (ID: {entry_id}). Skipping entry.")
                    continue # Skip if generation returned nothing

            except Exception as e:
                print(f"  Error during generation or parsing process for image_0 (ID: {entry_id}): {e}")
                # Save raw response if available
                if desc0_raw:
                    with open(entry_output_dir / "image_0_exception_error.txt", "w") as err_file:
                        err_file.write(f"Image: {img0_path.name}\nException: {e}\nRaw Response:\n{desc0_raw}")
                continue # Skip this entry on error

            # --- Process image_1 (Similar logic as image_0) ---
            print(f"  Generating description for image_1: {img1_path.name}")
            desc1_json = None
            desc1_raw = None # Initialize raw response
            try:
                # Step 1: Generate raw description
                desc1_raw = generate_single_img_visual_analysis(
                    str(img1_path), VISUAL_CONCEPT_PROMPT, model, temperature, max_tokens
                )

                if desc1_raw: # Check if generation succeeded
                    try:
                        # Step 2: Attempt direct parsing
                        cleaned_direct = re.sub(r'^```json\s*', '', desc1_raw.strip(), flags=re.IGNORECASE)
                        cleaned_direct = re.sub(r'\s*```$', '', cleaned_direct).strip()
                        if cleaned_direct.startswith('{') and cleaned_direct.endswith('}'):
                            desc1_json = json.loads(cleaned_direct)
                            print(f"  Successfully parsed raw JSON for image_1 (ID: {entry_id}).")
                        else:
                            raise json.JSONDecodeError("Response not wrapped in {} after basic cleaning", cleaned_direct, 0)

                    except json.JSONDecodeError as direct_error:
                        print(f"  Direct JSON parsing failed for image_1 (ID: {entry_id}): {direct_error}. Attempting LLM cleaning...")
                        # Step 3: If direct parsing fails, use the LLM cleaning function
                        desc1_json = parse_llm_response_to_json(desc1_raw, model, temperature, max_tokens)

                        if desc1_json is None:
                            print(f"  Warning: Failed to parse JSON description even after LLM cleaning for image_1 (ID: {entry_id}). Skipping entry.")
                            # Save the raw response for debugging
                            with open(entry_output_dir / "image_1_parse_error.txt", "w") as err_file:
                                err_file.write(f"Image: {img1_path.name}\nError: Failed both direct and LLM-cleaned parsing.\nRaw Response:\n{desc1_raw}")
                            continue # Skip this entry
                        else:
                            print(f"  Successfully parsed JSON for image_1 (ID: {entry_id}) after LLM cleaning.")
                else:
                    print(f"  Warning: Received empty response from generation for image_1 (ID: {entry_id}). Skipping entry.")
                    continue # Skip if generation returned nothing

            except Exception as e:
                print(f"  Error during generation or parsing process for image_1 (ID: {entry_id}): {e}")
                # Save raw response if available
                if desc1_raw:
                    with open(entry_output_dir / "image_1_exception_error.txt", "w") as err_file:
                        err_file.write(f"Image: {img1_path.name}\nException: {e}\nRaw Response:\n{desc1_raw}")
                continue # Skip this entry on error


            # --- Create and save the final JSON ---
            # This part only runs if both descriptions were successfully parsed
            final_json_data = entry_data.copy() # Start with original metadata
            final_json_data["image_0_description"] = desc0_json
            final_json_data["image_1_description"] = desc1_json

            try:
                with open(final_json_path, "w") as outfile:
                    json.dump(final_json_data, outfile, indent=2)
                print(f"  Successfully saved final description to {final_json_path}")
            except Exception as e:
                print(f"  Error saving final JSON for ID {entry_id} to {final_json_path}: {e}")

        print("\nWinoground processing finished.")

    except FileNotFoundError:
        print(f"Error: Could not open metadata file at {metadata_path}")
    except Exception as e:
        print(f"An unexpected error occurred during processing: {e}")
        raise # Re-raise the exception for debugging
