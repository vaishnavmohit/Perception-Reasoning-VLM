import base64
import os
import re
from io import BytesIO
from PIL import Image
import gc
import json

def validate_image(image_path):
    try:
        img = Image.open(image_path)
        img.verify()  # This will throw an error if the image is not valid
        print(f"Image at {image_path} is valid.")
    except Exception as e:
        print(f"Error with image {image_path}: {e}")
        raise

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

def save_to_markdown(data_list, image_paths, file_path):
    """
    Save image descriptions and corresponding image paths to a Markdown file.

    Args:
        data_list (list): List of image descriptions as strings.
        image_paths (list): List of image file paths corresponding to the descriptions.
        file_path (str): Path to the Markdown file to save.
    """
    if len(data_list) != len(image_paths):
        raise ValueError("The number of descriptions and image paths must match.")
    
    try:
        with open(file_path, "w") as md_file:
            for idx, (description, image_path) in enumerate(zip(data_list, image_paths), 1):
                # Convert \n and \t into readable Markdown format
                description_md = description.replace("\n\n", "\n\n").replace("\n\t+ ", "\n  - ").replace("\t+ ", "- ").replace("\n*", "\n-")
                
                # Write the title for each description
                md_file.write(f"## Image {idx}\n\n")
                md_file.write(f"**Image Path**: `{image_path}`\n\n")
                md_file.write(description_md.strip() + "\n\n")
        
        print(f"Descriptions successfully saved to {file_path}")
    except Exception as e:
        print(f"An error occurred while saving to Markdown: {e}")

def encode_image_to_base64_shrink(image_path, max_dimension=1024, max_size_mb=4):
    try:
        image = Image.open(image_path)
        if image.mode == "RGBA" or image.mode == "P":
            image = image.convert("RGB")

        # Extract file extension (default to 'JPEG' if unsupported or missing)
        file_extension = os.path.splitext(image_path)[1].lower()[1:]  # Remove the dot (e.g., '.jpg' -> 'jpg')
        supported_formats = {"jpeg", "jpg", "png", "bmp", "webp"}  # Supported formats for PIL saving
        if file_extension.lower() not in supported_formats:
            print(f"Unsupported format '{file_extension}', defaulting to 'JPEG'.")
            file_extension = "jpeg"
        elif file_extension == "jpg":
            file_extension = "jpeg"  # Normalize 'jpg' to 'jpeg' for PIL compatibility

        # Resize image to meet max_dimension constraint
        if max(image.size) > max_dimension:
            scale_factor = max_dimension / max(image.size)
            image = image.resize(
                (int(image.width * scale_factor), int(image.height * scale_factor)),
                Image.Resampling.LANCZOS,
            )

        while True:
            # Save to buffer
            buffered = BytesIO()
            image.save(buffered, format=file_extension.upper())
            buffered.seek(0)

            # Encode to Base64
            base64_image = base64.b64encode(buffered.read()).decode("utf-8")

            if len(base64_image) <= max_size_mb * 1_048_576 * 3 / 4:
                break  # Stop resizing if size is within limit

            # Resize further
            image = image.resize(
                (int(image.width * 0.9), int(image.height * 0.9)),
                Image.Resampling.LANCZOS,
            )

            # Release memory
            del buffered
            gc.collect()

        del image
        gc.collect()
        return base64_image

    except Exception as e:
        print(f"Error encoding image: {e}")
        raise

def read_json_for_eval(file_path):
    try:
        with open(file_path, 'r') as file:
            data = json.load(file)
            if len(data) == 13:
                modified_data = []
                for element in data:
                    if "ImagePath" in element:
                        del element["ImagePath"]
                    modified_data.append(element)
                return modified_data
            else:
                print(f"The JSON file contains {len(data)} elements, not 13.")
                return []
    except FileNotFoundError:
        print("The specified file was not found.")
        return []
    except json.JSONDecodeError:
        print("Error decoding JSON from the file.")
        return []

def read_json_for_descriptions(file_path):
    """
    Reads a JSON file containing a list of scene descriptions, extracts the
    'Scene Description' and 'Summary' from each, and returns a list of strings,
    where each string combines the description and summary for one item.

    Args:
        file_path: Path to the JSON file.

    Returns:
        A list of strings.  Each string contains the concatenated scene
        description and summary for one item in the input JSON. Returns an
        empty list if an error occurs.  The length of the list will be
        equal to the number of valid scene descriptions in the input file.
    """
    try:
        with open(file_path, 'r') as file:
            data = json.load(file)

        if not isinstance(data, list):
            print("Error: The JSON file should contain a list of descriptions.")
            return []

        result_list = []
        for i, item in enumerate(data):
            if (
                "Scene" in item
                and isinstance(item["Scene"], dict)
                and "Description" in item["Scene"]
                and isinstance(item["Scene"]["Description"], str)
                and "Summary" in item
                and isinstance(item["Summary"], str)
            ):
                description = item["Scene"]["Description"]
                summary = item["Summary"]
                combined_text = f"Scene Description: {description}\nSummary: {summary}"
                result_list.append(combined_text)
            else:
                print(f"Error: 'Scene Description' or 'Summary' missing or invalid in item {i+1}.")
                # Choose: continue (skip invalid item) or return [] (strict)
                continue  # Lenient: skip this item
                # return [] # Strict: return empty list on any error
        return result_list  # Return the list of strings

    except FileNotFoundError:
        print("Error: The specified file was not found.")
        return []
    except json.JSONDecodeError:
        print("Error: Invalid JSON format.")
        return []
    except Exception as e:
        print(f"An unexpected error occurred: {e}")
        return []
    
def correct_json_format(content):
    # Attempt to fix common JSON errors
    # 1. Add missing commas between JSON objects
    content = re.sub(r'}\s*{', '},{', content)
    
    # 2. Ensure the JSON content is enclosed in square brackets if it's a list of objects
    if not content.startswith('['):
        content = '[' + content
    if not content.endswith(']'):
        content = content + ']'

    return content

def encode_image_to_base64(image_path):
    """
    Reads an image file and encodes its content to a Base64 string.
    
    Args:
        image_path (str): Path to the image file.
    
    Returns:
        str: Base64 encoded string of the image content.
    """
    try:
        # Check if the image is valid
        # validate_image(image_path)

        with open(image_path, "rb") as image_file:
            return base64.b64encode(image_file.read()).decode("utf-8")
    except FileNotFoundError as e:
        print(f"Error: File not found at {image_path}")
        raise
    except Exception as e:
        print(f"An unexpected error occurred while encoding the image: {e}")
        raise

def extract_details(text):
    # Define regular expressions for each section
    analysis_pattern = r'- \*\*Analysis\*\*: (.*?)(?=\n- \*\*|$)'
    rule_pattern = r'- \*\*Rule\*\*: (.*?)(?=\n- \*\*|$)'
    test_image_pattern = r'- \*\*Test Image\*\*: (.*?)(?=\n- \*\*|$)'
    conclusion_pattern = r'- \*\*Conclusion\*\*: (.*?)(?=\n- \*\*|$)'

    # Extract details using the regular expressions
    analysis = re.search(analysis_pattern, text, re.DOTALL)
    rule = re.search(rule_pattern, text, re.DOTALL)
    test_image = re.search(test_image_pattern, text, re.DOTALL)
    conclusion = re.search(conclusion_pattern, text, re.DOTALL)

    # Return extracted details in a dictionary
    return {
        "Analysis": analysis.group(1).strip() if analysis else None,
        "Rule": rule.group(1).strip() if rule else None,
        "Test Image": test_image.group(1).strip() if test_image else None,
        "Conclusion": conclusion.group(1).strip() if conclusion else None
    }