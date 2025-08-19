import importlib
import json
import os
from pathlib import Path

import pandas as pd
from pathlib import Path
from utils.env import load_env

from utils.llm_multi import llm_inference_stage1
from prompts.natural.multi_test import visual_concept_test_prompt


# Load environment variables from .env file
load_env(dotenv_path=Path(__file__).resolve().parent.parent / 'env' / '.env')

def load_dataset_module(dataset_name):
    try:
        module = importlib.import_module(f"dataset.{dataset_name}")
        return module
    except ImportError:
        raise ValueError(f"Dataset module '{dataset_name}' not found.")

def generate_multi_test_img_visual_analysis(image_path, image_path_arr, prompt, m, n, model, temp=0.0, max_tokens=3000):
    """
    Sends a request to the OpenAI API to analyze the provided image based on the given prompt.

    Args:
        image_path_arr (list): List of image file paths.
        prompt (str): The text prompt describing the task.
        model (str): The model to use for the analysis.

    Returns:
        dict: The response from the OpenAI API.
    """
    try:
        result = llm_inference_stage1(model_name=model, prompt=prompt, image_path=image_path, image_path_arr=image_path_arr, temp=temp, max_tokens=max_tokens, include_test=True)
        return result
    except Exception as e:
        print(f"An unexpected error occurred during the API request: {e}")
        raise

def process_result(result_str):
    """
    Processes the result string, handling both list and dictionary cases.

    Args:
        result_str (str): The JSON string to process.

    Returns:
        dict: The parsed JSON dictionary.
        None: If the input is not a valid JSON or if there's an error
    """
    try:
        result = json.loads(result_str)

        if isinstance(result, list):
            if not result: #handling an empty list case.
                print("Warning: Received an empty list. Returning None.")
                return None
            # If it's a list, assume we want the first element (which should be a dict)
            result_dict = result[0]
            if not isinstance(result_dict, dict):
                print("Error: First element in the list is not a dictionary.")
                return None

        elif isinstance(result, dict):
            # If it's a dictionary, use it directly
            result_dict = result
        else:
            print("Error: JSON data is not a list or dictionary.")
            return None

        return result_dict

    except json.JSONDecodeError as e:
        print(f"Error decoding JSON: {e}")
        return None
    except IndexError as e:
        print(f"Error accessing list element: {e}")
        return None
    except Exception as e:
        print(f"An unexpected error occurred: {e}")
        return None
    
def process_samples(dataset_name, json_path, image_path, output_base_dir, num_samples, m, n, model, temp, max_tokens):
    """
    Processes multiple samples from the JSON file.
    
    Args:
        json_path (str): Path to the JSON file.
        image_path (str): Base path to the images.
        output_base_dir (str): Base directory for output files.
        num_samples (int): Number of samples to process.
        m (int): Number of positive samples.
        n (int): Number of negative samples.
    """
    try:
        # Define the results file path
        results_file = os.path.join(output_base_dir, "results.xlsx")

        # Load existing results if the file exists, otherwise create a new DataFrame
        if os.path.exists(results_file):
            df = pd.read_excel(results_file)
        else:
            columns = [
                    "concept",
                    "caption",
                    "uid",
                    "test_cat_label",
                    "test_id",
                    "m",
                    "n",
                    "test_analysis",
                    "rule_identified",
                    "test_image_summary",
                    "test_category_identified",
                    "complete_output",
                    "commonsense",
                    "model",
                    "categorization_analysis"
                ]
            df = pd.DataFrame(columns=columns)

        with open(json_path, "r") as file:
            data = json.load(file)
        
        dataset = load_dataset_module(dataset_name)

        for i, sample in enumerate(data[:num_samples]):
            test_id = sample["test_id"]
            
            # Check if the test_id already exists in the DataFrame
            if test_id in df["test_id"].values:
                print(f"Skipping test_id {test_id} as it already exists in results.")
                continue  # Skip this sample
            try:
                image_paths, concept, caption, uid, test_cat, commonsense = dataset.read_sample(json_path, test_id, m, n)
                # Further processing...
            except Exception as e:
                print(f"Error processing sample {test_id}: {e}")

            # image_paths, concept, caption, uid, test_cat, commonsense = read_sample(json_path, test_id, m, n)
            try:
                VISUAL_CONCEPT_PROMPT = visual_concept_test_prompt(m, n)
            except Exception as e:
                print(f"An unexpected error occurred during the API request: {str(e)}")
                raise
            
            print(f"Processing UID: {uid} ({i+1}/{num_samples})")
            result = generate_multi_test_img_visual_analysis(image_path, image_paths, VISUAL_CONCEPT_PROMPT, m, n, model, temp, max_tokens)

            output_dir = os.path.join(output_base_dir, "folders", uid)
            Path(output_dir).mkdir(parents=True, exist_ok=True)
            output_path = os.path.join(output_dir, f"{test_id}_result.json")
            
            with open(output_path, 'w') as json_file:
                json.dump(json.loads(result), json_file, indent=4)  # Pretty print with 
            print(f"Saved analysis for UID {uid} to {output_path}")

            result_dict = process_result(result)
            # Prepare the data to append to the DataFrame
            result_data = {
                "concept": concept,
                "caption": caption,
                "uid": uid,
                "test_cat_label": test_cat,
                "test_id": test_id,
                "m": m,
                "n": n,
                "test_analysis": result_dict["Analysis"],
                "rule_identified": result_dict["Rule"],
                "test_image_summary": result_dict["Test Image"],
                "test_category_identified": result_dict["Conclusion"],
                "complete_output": result,
                "commonsense": commonsense,
                "model": model,
            }
            
            # Convert the new data to a DataFrame
            result_df = pd.DataFrame([result_data])

            # Concatenate the new data to the existing DataFrame
            df = pd.concat([df, result_df], ignore_index=True)
            
            # Save the DataFrame after each iteration to avoid data loss
            df.to_excel(results_file, index=False)
            print(f"Saved results to {results_file} after processing test_id {test_id}")
        
    except Exception as e:
        print(f"Error processing samples: {e}")
        raise

def test_visual_concepts(dataset, image_path, json_path, output_base_dir, num_samples, m, n, model, temperature, max_tokens):
    """
    Test visual concepts using the provided parameters.

    Args:
        image_path (str): Path to the image directory.
        json_path (str): Path to the JSON file.
        output_base_dir (str): Directory to save the output.
        num_samples (int): Number of samples to process.
        m (int): Number of positive samples.
        n (int): Number of negative samples.
        model (str): Model to use (e.g., GPT-4).
        temperature (float): Temperature parameter for OpenAI API.
        max_tokens (int): Max tokens parameter for OpenAI API.

    Returns:
        str: Summary or status of the test.

    Raises:
        Exception: Re-raises any exceptions encountered during execution.
    """
    try:
        # Call the processing function or logic for this test
        process_samples(
            dataset_name = dataset,
            json_path=json_path,
            image_path=image_path,
            output_base_dir=output_base_dir,
            num_samples=num_samples,
            m=m,
            n=n,
            model=model,
            temp=temperature,
            max_tokens=max_tokens
        )
        return "Test completed successfully."
    except FileNotFoundError as e:
        print(f"FileNotFoundError: {e}")
        raise  # Re-raise the exception for further handling
    except ValueError as e:
        print(f"ValueError: {e}")
        raise  # Re-raise the exception for further handling
    except Exception as e:
        print(f"An unexpected error occurred: {e}")
        raise  # Re-raise the exception for further handling