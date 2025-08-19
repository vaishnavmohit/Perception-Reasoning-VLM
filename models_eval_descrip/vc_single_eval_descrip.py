"""Evaluation helpers for single-image description-based experiments.

This module provides functions to run evaluation over Bongard-style datasets using
LLM-driven descriptions stored in JSON form.
"""

import importlib
import json
import os
import time
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from utils.env import load_env
from utils.common import read_json_for_descriptions
from utils.llm_single import llm_inference_text

# Load environment variables from .env file
load_env(dotenv_path=Path(__file__).resolve().parent.parent / "env" / ".env")

def load_dataset_module(dataset_name):
    try:
        module = importlib.import_module(f"dataset.{dataset_name}")
        return module
    except ImportError:
        raise ValueError(f"Dataset module '{dataset_name}' not found.")
    
# Define the visual analysis prompt
def system_eval_prompt():
    return """
        You are an expert in visual reasoning and analysis, working with complex datasets such as the Bongard dataset. Your task is to analyze descriptions of images from two categories (cat_2 and cat_1) along with a test image, provided in JSON format. 

        The goal is to:
        1. Identify the **common characteristics or patterns** in the positive samples (cat_2) that distinctly separate them from the negative samples (cat_1).
        2. Derive a **clear and concise rule** that defines the positive samples.
        3. Apply this rule to the test image and categorize it as belonging to either cat_1 or cat_2.

        Ensure the output is clear, concise, and follows the provided json format:
        - **Analysis**: Provide a brief analysis of the distinguishing characteristics or patterns.
        - **Rule**: State the rule that separates cat_2 from cat_1.
        - **Test Image**: Analyze the test image based on the derived rule.
        - **Conclusion**: Clearly state whether the test image belongs to cat_1 or cat_2.

        Respond in the json format provided, and avoid unnecessary explanations or text.
        """ 

def user_eval_prompt(all_image_specs, m, n):
    return f"""
        We are working with the Bongard dataset, which contains {m} images in cat_2 (positive samples) and {n} images in cat_1 (negative samples). These categories are defined as follows:
        - Cat_2: Positive samples that follow a single common rule.
        - Cat_1: Negative samples that may not follow any specific rule.

        The image descriptions for the positive samples, negative samples, and the test image are provided in JSON format. Analyze the common patterns or characteristics in the cat_2 samples that distinguish them from cat_1 samples.

        Your task is to:
        1. Derive the rule that defines the cat_2 samples.
        2. Apply this rule to categorize the test image.

        Here are the image descriptions:

        ### Positive Samples (cat_2):
        {all_image_specs[:m]}

        ### Negative Samples (cat_1):
        {all_image_specs[m:m+n]}

        ### Test Image:
        {all_image_specs[-1]}

        Provide your output in the following format:
        {{
            **Analysis**: (summarize our analysis here)
            **Rule**: (The distinguishing rule here)
            **Test Image**: (summarize Test image details)
            **Conclusion**: (cat_1 or cat_2)
        }}
        """

def generate_single_img_visual_analysis(all_image_specs, model, temp, num_ctx, max_tokens, m, n):
    """
    Sends a request to the OpenAI API to analyze the provided images based on the given prompt.
    
    Args:
        all_image_specs (list): List of image file paths.
        prompt (str): The text prompt describing the task.
        model (str): The model to use for the analysis.
        temp (float): temperature for LLM
        max_tokens (int): output tokens for LLM
        m (int): positive samples
        n (int): negative samples
    
    Returns:
        list: A list of JSON responses for each image.
    """
    
    try:
        system_prompt = system_eval_prompt()
        user_prompt = user_eval_prompt(all_image_specs, m, n)
        eval_response = llm_inference_text(model_name=model, user_prompt=user_prompt, system_prompt=system_prompt, temp=temp, max_tokens=max_tokens)
    except Exception as e:
        print(f"Error during processing: {e}")
        raise

    return eval_response

def process_samples(dataset_name, json_path, image_path, output_base_dir, num_samples, m, n, model, temp, max_tokens, num_ctx, component_dir):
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
                _, concept, caption, uid, test_cat, commonsense = dataset.read_sample(json_path, test_id, m, n)
            except Exception as e:
                print(f"Error processing sample {test_id}: {e}")
                continue
            
            # derive the json path where image components are already saved by GPT 4o
            # gpt_com_dir = "$HOME/output/Bongard_OpenWorld_single_test"
            component_path = os.path.join(component_dir, "folders", uid, test_id+'_analysis.json')
            if os.path.exists(component_path):
                time.sleep(15)
                img_arr = read_json_for_descriptions(component_path)
                print(f"Processing UID: {uid} ({i+1}/{num_samples})")
                # extract each image labels and save them to respective folders
                result = generate_single_img_visual_analysis(img_arr, model, temp, num_ctx, max_tokens, m, n)

                output_dir = os.path.join(output_base_dir, "folders", uid)
                Path(output_dir).mkdir(parents=True, exist_ok=True)
                output_path = os.path.join(output_dir, f"{test_id}_result.json")
                
                result_dict = json.loads(result)

                # Save the enriched data as a readable JSON file
                with open(output_path, 'w') as json_file:
                    json.dump(result_dict, json_file, indent=4)  # Pretty print with indentation

                print(f"Saved analysis for UID {uid} to {output_path}")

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

def test_visual_concepts(dataset, image_path, json_path, output_base_dir, num_samples, m, n, model, temperature, max_tokens, num_ctx, component_dir):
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
            max_tokens=max_tokens,
            num_ctx=num_ctx,
            component_dir=component_dir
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