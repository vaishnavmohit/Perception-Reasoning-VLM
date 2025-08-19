import importlib
import json
import os
import time
from pathlib import Path

# import google.generativeai as genai
import pandas as pd
from dotenv import load_dotenv
from pathlib import Path
from utils.env import load_env
from tqdm import tqdm

from utils.common import extract_details
from utils.llm_single import llm_inference_multimodal, llm_inference_text
from prompts.natural.single import visual_concept_prompt, system_eval_prompt, user_eval_prompt

# Load environment variables from .env file
load_env(dotenv_path=Path(__file__).resolve().parent.parent / 'env' / '.env')

def load_dataset_module(dataset_name):
    try:
        module = importlib.import_module(f"dataset.{dataset_name}")
        return module
    except ImportError:
        raise ValueError(f"Dataset module '{dataset_name}' not found.")

def generate_single_img_visual_analysis(image_path, image_path_arr, prompt, model, temp, max_tokens, m, n):
    """
    Sends a request to the OpenAI API to analyze the provided images based on the given prompt.
    
    Args:
        image_path (str): Base path to the images.
        image_path_arr (list): List of image file paths.
        prompt (str): The text prompt describing the task.
        temp (float): temperature for LLM
        max_tokens (int): output tokens for LLM
        m (int): positive samples
        n (int): negative samples
    
    Returns:
        list: A list of JSON responses for each image.
    """
    all_image_specs = []  # List to collect outputs

    for i in tqdm(range(len(image_path_arr))):  # Corrected the loop
        image_specs = llm_inference_multimodal(model_name=model, prompt=prompt, image_path=os.path.join(image_path, image_path_arr[i]), temp=temp, max_tokens=max_tokens)
        all_image_specs.append(image_specs)  # Append to the list

    system_prompt = system_eval_prompt()
    user_prompt = user_eval_prompt(all_image_specs, m, n)
    eval_response = llm_inference_text(model_name=model, user_prompt=user_prompt, system_prompt=system_prompt, temp=temp, max_tokens=max_tokens)

    return eval_response, all_image_specs


def save_readable_json(data_list, image_paths, file_path):
    """
    Save a list of JSON string objects to a readable JSON file with image paths included.
    
    Args:
        data_list (list): List of JSON string objects describing images.
        image_paths (list): List of image paths corresponding to the JSON descriptions.
        file_path (str): Path to the output file.
    """
    try:
        if len(data_list) != len(image_paths):
            raise ValueError("Mismatch between number of image descriptions and image paths.")

        # Parse each JSON string and add the corresponding image path
        parsed_data = []
        for i, json_str in enumerate(data_list):
            json_obj = json.loads(json_str)  # Parse the JSON string into a dictionary
            json_obj['ImagePath'] = image_paths[i]  # Add the image path
            parsed_data.append(json_obj)

        # Save the enriched data as a readable JSON file
        with open(file_path, 'w') as json_file:
            json.dump(parsed_data, json_file, indent=4)  # Pretty print with indentation

        print(f"JSON output with image paths saved successfully to {file_path}")
    except json.JSONDecodeError as e:
        print(f"JSON decoding error: {e}")
    except ValueError as ve:
        print(f"Value error: {ve}")
    except Exception as e:
        print(f"An error occurred while saving the JSON output: {e}")

def process_samples(dataset_name, json_path, image_path, output_base_dir, num_samples, m, n, model, temp, max_tokens):
    """
    Processes multiple samples from the JSON file.
    
    Args:
        dataset_name (str): Name of the dataset module.
        json_path (str): Path to the JSON file.
        image_path (str): Base path to the images.
        output_base_dir (str): Base directory for output files.
        num_samples (int): Number of samples to process.
        m (int): Number of positive samples.
        n (int): Number of negative samples.
        model (object): Model used for analysis.
        temp (float): Temperature for the model's response generation.
        max_tokens (int): Max tokens for the model's response.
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
                ]
            df = pd.DataFrame(columns=columns)
        # Define the results file path

        # # Create directory if it does not exists
        # Path(output_base_dir).mkdir(parents=True, exist_ok=True)

        # # Load existing results if the file exists, otherwise create a new JSON file
        # if os.path.exists(results_file):
        #     with open(results_file, "r") as json_file:
        #         existing_results = json.load(json_file)
        #     df = pd.DataFrame(existing_results)
        # else:
        #     df = pd.DataFrame(columns=["test_id"])  # Empty DataFrame for consistency

        # Load the dataset module
        dataset = load_dataset_module(dataset_name)
        
        # Load the data to process
        with open(json_path, "r") as f:
            data = json.load(f)

        for i, sample in enumerate(data[:num_samples]):
            test_id = sample["test_id"]
            
            # Check if the test_id already exists in the results.json file
            if test_id in df["test_id"].values:
                print(f"Skipping test_id {test_id} as it already exists in results.")
                continue  # Skip this sample

            try:
                # Read sample data from the dataset
                image_paths, concept, caption, uid, test_cat, commonsense = dataset.read_sample(json_path, test_id, m, n)
            except Exception as e:
                print(f"Error processing sample {test_id}: {e}")
                continue

            # Prepare the visual concept prompt
            VISUAL_CONCEPT_PROMPT = visual_concept_prompt()
            
            print(f"Processing UID: {uid} ({i+1}/{num_samples})")
            # extract each image labels and save them to respective folders
            result, all_image_specs = generate_single_img_visual_analysis(image_path, image_paths, VISUAL_CONCEPT_PROMPT, model, temp, max_tokens, m, n)

            output_dir = os.path.join(output_base_dir, "folders", uid)
            Path(output_dir).mkdir(parents=True, exist_ok=True)
            output_analysis_path = os.path.join(output_dir, f"{test_id}_analysis.json")
            output_path = os.path.join(output_dir, f"{test_id}_result.json")
            
            try:
                save_readable_json(all_image_specs, image_paths, output_analysis_path)
            except Exception as e:
                print(f"Error saving json: {e}")
                raise
                
            # Commenting for now
            with open(output_path, 'w') as json_file:
                json.dump(json.loads(result), json_file, indent=4)  # Pretty print with indentation
            # Writing the MD file instead JSON
            # with open(output_path, "w") as file:
            #     file.write(result)
            print(f"Saved analysis for UID {uid} to {output_path}")
            
            # result_dict = extract_details(result)
            result_dict = json.loads(result)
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


# if __name__ == '__main__':
#     model = "gemini-2.0-flash-exp"
#     genai.configure(api_key=GEMINI_API_KEY)
#     client, rpm = genai.GenerativeModel(model), 8
#     last_call, sleep = 0., 60 // rpm + 1

#     while 1:
#         try:
#             test_visual_concepts(
#                 dataset="bongard_openworld",
#                 image_path="/home/e/IdeaProjects/PhD-projects/projects/bongard/",
#                 json_path="/home/e/IdeaProjects/PhD-projects/projects/bongard/rearranged_bongard.json",
#                 output_base_dir="/home/e/IdeaProjects/PhD-projects/projects/bongard/results/gemini_single",
#                 num_samples=503,  # 500
#                 m=6,
#                 n=6,
#                 model=model,
#                 temperature=0,
#                 max_tokens=3000
#             )
#             break
#         except Exception as e:
#             time.sleep(10)
#             print(f"err {repr(e)}")