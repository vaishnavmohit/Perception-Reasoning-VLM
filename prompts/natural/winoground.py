# --- Modified text_score_prompt ---
def text_score_prompt(image_description, caption_0, caption_1):
    '''
    Generates a prompt for an LLM to determine if an image description has a higher possibility
    of matching caption_0 or caption_1 by evaluating each match individually and comparing them,
    using a detailed JSON description and commonsense reasoning.

    Args:
        image_description (str): A JSON string description of an image.
        caption_0 (str): The first candidate caption.
        caption_1 (str): The second candidate caption.

    Returns:
        str: The formatted prompt string.
    '''
    # Ensure image_description is treated as a string.
    # The calling code should json.dumps() the dict before passing.
    prompt = f"""You are provided with a detailed JSON description of a single image and two different captions (Caption 0 and Caption 1). Your task is to evaluate how well the image description matches *each* caption individually, determine which caption provides a stronger match (higher possibility), and explain why. Apply commonsense reasoning where needed.

    **Image Description (JSON):**
    ```json
    {image_description}```

    **Caption 0:** "{caption_0}"
    **Caption 1:** "{caption_1}"

    **Instructions:**
    1.  **Deconstruct Image Description:** Identify the main entities (using `id`s), actions (`Activities`), attributes (`characteristics`, `properties`), and relationships (`Spatial Relationships`) detailed in the JSON description. Use commonsense to understand the full context implied by the description.
    2.  **Evaluate Match with Caption 0:** Systematically check how well the key elements identified in Caption 0 (entities, actions, attributes, relationships) are supported by the details in the `Image Description` JSON.
        *   Look for specific `id`s, `characteristics`, `actor_ids`, `target_ids`, `action` descriptions, `relationship` types, etc., in the JSON that align with Caption 0's elements.
        *   Use commonsense reasoning to map JSON details to caption terms (e.g., `characteristics` like "elderly" might correspond to "old person").
        *   Assess the overall strength of the match (e.g., "strong support", "partial support", "weak support", "contradiction"). Note any discrepancies.
    3.  **Evaluate Match with Caption 1:** Perform the same systematic check and assessment against Caption 1.
        *   Look for specific JSON details supporting or contradicting Caption 1's elements.
        *   Use commonsense reasoning.
        *   Assess the overall strength of the match for Caption 1. Note any discrepancies.
    4.  **Compare Matches and Conclude:** Compare the strength of the match assessed for Caption 0 versus Caption 1. Explain *why* the image description represents one caption with a higher possibility or accuracy than the other. Highlight the specific JSON details (or lack thereof) that lead to this conclusion. Explicitly mention where commonsense was applied during the evaluation or comparison.
    5.  **Categorize:** Assign 'cat_0' if the image description has a higher possibility of matching Caption 0, or 'cat_1' if it has a higher possibility of matching Caption 1.

    Return your response strictly in the following JSON format:
    {{
        "analysis": (Your detailed analysis comparing the match strength for each caption against the image description, explaining why one is a better fit, and noting the use of commonsense),
        "category": ('cat_0' or 'cat_1')
    }}

    Do not include any text outside of the JSON structure. Your decision must be based on evaluating the match between the image description and each caption, then comparing those evaluations.
    """
    return prompt

# --- Modified image_score_prompt ---
def image_score_prompt(caption, image_0_description, image_1_description):
    '''
    Generates a prompt for an LLM to determine if a caption has a higher possibility
    of matching image_0_description or image_1_description by evaluating each match
    individually and comparing them, using detailed JSON descriptions and commonsense reasoning.

    Args:
        caption (str): The caption to evaluate.
        image_0_description (str): The JSON string description of the first image.
        image_1_description (str): The JSON string description of the second image.

    Returns:
        str: The formatted prompt string.
    '''
    # Ensure descriptions are treated as strings.
    # The calling code should json.dumps() the dicts before passing.
    prompt = f"""You are provided with a single caption and detailed JSON descriptions of two different images (Image 0 and Image 1). Your task is to evaluate how well the caption matches *each* image description individually, determine which description provides a stronger match (higher possibility), and explain why. Apply commonsense reasoning where needed.

    **Caption**: "{caption}"

    **Image 0 Description (JSON):**
    ```json
    {image_0_description}```

    **Image 1 Description (JSON):**
    ```json
    {image_1_description}```

    **Instructions:**
    1.  **Deconstruct Caption:** Identify the main entities, actions, attributes, and relationships mentioned in the caption (e.g., "old person", "kisses", "young person"). Use commonsense to understand the full context implied by the caption.
    2.  **Evaluate Match with Image 0:** Systematically check how well the key elements identified in the caption are supported by the details in `Image 0 Description`.
        *   Look for specific `id`s, `characteristics`, `actor_ids`, `target_ids`, `action` descriptions, `relationship` types, etc., in the JSON that align with the caption's elements.
        *   Use commonsense reasoning to map caption terms to JSON details (e.g., "old person" might correspond to `characteristics` like "elderly").
        *   Assess the overall strength of the match (e.g., "strong support", "partial support", "weak support", "contradiction"). Note any discrepancies.
    3.  **Evaluate Match with Image 1:** Perform the same systematic check and assessment against `Image 1 Description`.
        *   Look for specific JSON details supporting or contradicting the caption's elements.
        *   Use commonsense reasoning.
        *   Assess the overall strength of the match for Image 1. Note any discrepancies.
    4.  **Compare Matches and Conclude:** Compare the strength of the match assessed for Image 0 versus Image 1. Explain *why* one description represents the caption with a higher possibility or accuracy than the other. Highlight the specific JSON details (or lack thereof) from *both* descriptions that lead to this conclusion. Explicitly mention where commonsense was applied during the evaluation or comparison.
    5.  **Categorize:** Assign 'cat_0' if the caption has a higher possibility of matching Image 0 Description, or 'cat_1' if it has a higher possibility of matching Image 1 Description.

    Return your response strictly in the following JSON format:
    {{
        "analysis": (Your detailed analysis comparing the match strength for each description against the caption, explaining why one is a better fit, and noting the use of commonsense),
        "category": ('cat_0' or 'cat_1')
    }}

    Do not include any text outside of the JSON structure. Your decision must be based on evaluating the match between the caption and each description, then comparing those evaluations.
    """
    return prompt

def mm_text_score_prompt(image_description, caption_0, caption_1):
    '''
    Generates a prompt for an LLM to determine if an image description has a higher possibility
    of matching caption_0 or caption_1 by evaluating each match individually and comparing them,
    using a base64-encoded image and commonsense reasoning.

    Args:
        image_description (str): A base64-encoded image.
        caption_0 (str): The first candidate caption.
        caption_1 (str): The second candidate caption.

    Returns:
        str: The formatted prompt string.
    '''
    # Ensure image_description is treated as a string.
    # The calling code should json.dumps() the dict before passing.
    prompt = f"""You are provided with a detailed JSON description of a single image and two different captions (Caption 0 and Caption 1). Your task is to evaluate how well the image matches *each* caption individually, determine which caption provides a stronger match (higher possibility), and explain why. Apply commonsense reasoning where needed.

    **Image (base64-encoded):**
    ```
    {image_description}```

    **Caption 0:** "{caption_0}"
    **Caption 1:** "{caption_1}"

    **Instructions:**
    1.  **Deconstruct Image:** Identify the main entities, actions, attributes, and relationships in the base64-encoded image. Use commonsense to understand the full context implied by the description.
    2.  **Evaluate Match with Caption 0:** Systematically check how well the key elements identified in Caption 0 (entities, actions, attributes, relationships) are supported by the details in the `Image`.
    3.  **Evaluate Match with Caption 1:** Perform the same systematic check and assessment against Caption 1.
        *   Look for specific details supporting or contradicting Caption 1's elements.
        *   Use commonsense reasoning.
        *   Assess the overall strength of the match for Caption 1. Note any discrepancies.
    4.  **Compare Matches and Conclude:** Compare the strength of the match assessed for Caption 0 versus Caption 1. Explain *why* the image represents one caption with a higher possibility or accuracy than the other. Highlight the specific details (or lack thereof) that lead to this conclusion. Explicitly mention where commonsense was applied during the evaluation or comparison.
    5.  **Categorize:** Assign 'cat_0' if the image has a higher possibility of matching Caption 0, or 'cat_1' if it has a higher possibility of matching Caption 1.

    Return your response strictly in the following JSON format:
    {{
        "analysis": (Your detailed analysis comparing the match strength for each caption against the image, explaining why one is a better fit, and noting the use of commonsense),
        "category": ('cat_0' or 'cat_1')
    }}

    Do not include any text outside of the JSON structure. Your decision must be based on evaluating the match between the image description and each caption, then comparing those evaluations.
    """
    return prompt

# --- Modified image_score_prompt ---
def mm_image_score_prompt(caption, image_0_description, image_1_description):
    '''
    Generates a prompt for an LLM to determine if a caption has a higher possibility
    of matching image_0_description or image_1_description by evaluating each match
    individually and comparing them, using detailed base64-encoded image and commonsense reasoning.

    Args:
        caption (str): The caption to evaluate.
        image_0_description (str): The JSON string description of the first image.
        image_1_description (str): The JSON string description of the second image.

    Returns:
        str: The formatted prompt string.
    '''
    # Ensure descriptions are treated as strings.
    # The calling code should json.dumps() the dicts before passing.
    prompt = f"""You are provided with a single caption and base64 format of two different images (Image 0 and Image 1). Your task is to evaluate how well the caption matches *each* image description individually, determine which description provides a stronger match (higher possibility), and explain why. Apply commonsense reasoning where needed.

    **Caption**: "{caption}"

    **Image 0 (base64-encoded image):**
    ```
    {image_0_description}```

    **Image 1 (base64-encoded image):**
    ```
    {image_1_description}```

    **Instructions:**
    1.  **Deconstruct Caption:** Identify the main entities, actions, attributes, and relationships mentioned in the caption (e.g., "old person", "kisses", "young person"). Use commonsense to understand the full context implied by the caption.
    2.  **Evaluate Match with Image 0:** Systematically check how well the key elements identified in the caption are supported by the details in `Image 0`.
    3.  **Evaluate Match with Image 1:** Perform the same systematic check and assessment against `Image 1`.
    4.  **Compare Matches and Conclude:** Compare the strength of the match assessed for Image 0 versus Image 1. Explain *why* one description represents the caption with a higher possibility or accuracy than the other. Highlight the specific details (or lack thereof) from *both* images that lead to this conclusion. Explicitly mention where commonsense was applied during the evaluation or comparison.
    5.  **Categorize:** Assign 'cat_0' if the caption has a higher possibility of matching Image 0, or 'cat_1' if it has a higher possibility of matching Image 1.

    Return your response strictly in the following JSON format:
    {{
        "analysis": (Your detailed analysis comparing the match strength for each description against the caption, explaining why one is a better fit, and noting the use of commonsense),
        "category": ('cat_0' or 'cat_1')
    }}

    Do not include any text outside of the JSON structure. Your decision must be based on evaluating the match between the caption and each description, then comparing those evaluations.
    """
    return prompt

def clean_json_response_prompt(json_description_string: str) -> str:
    """
    Generates a prompt for an LLM to validate and correct the formatting
    of a potentially malformed JSON string, making it more robust.

    Args:
        json_description_string: The string suspected to be a JSON object,
                                which might have formatting errors.

    Returns:
        A string containing the prompt for the LLM.
    """
    prompt = f"""You will be given a string that is intended to be a valid JSON object, but may contain formatting errors. Your task is to analyze this string and correct *only* the JSON formatting errors to ensure it is a valid JSON object according to standard JSON syntax.

    **Input JSON String:**
    ```
    {json_description_string}
    ```

    **Instructions:**
    1.  Carefully examine the input string for JSON syntax errors. Pay close attention to:
        *   Mismatched or missing curly braces `{{ }}` or square brackets `[ ]`.
        *   Missing or incorrect commas `,` between key-value pairs in objects or between elements in arrays.
        *   **Crucially, ensure there are NO trailing commas after the last element in any array or object.**
        *   Missing or incorrect quotation marks `"` around all keys and string values. (Standard JSON requires double quotes).
        *   Incorrect use of colons `:` between keys and values.
        *   Invalid characters or escape sequences within strings.
        *   Any other JSON syntax violations.
    2.  Correct *only* these formatting errors.
    3.  **Do NOT add, remove, or modify the actual textual content or data values.** Your sole purpose is to fix the structure and syntax.
    4.  If the input string is already valid JSON, return it exactly as is.
    5.  **Return *only* the corrected, valid JSON string.** Do not include any explanations, apologies, markdown formatting (like ```json), or any other text outside the JSON structure itself.

    **Output:**
    (The valid JSON string)
    """
    return prompt


# --- Keep the commented out original prompts for reference if needed ---
# def text_score_prompt(image_description, caption_0 and caption_1):
#     '''
#     write a prompt to say that you are provided (image_description, caption_0 and caption_1) as input and your task is to analyze if the image_description is more related to caption_0 or caption_1. return the output in a json format, with the following keys: analysis and category.
#     category = cat_1 if associated with caption_1 and cat_0 if associated with caption_0. Additionally write the analysis why the image description belong to cat_0 or cat_1.
#     '''
#     prompt = "" # Original placeholder
#     return prompt

# def image_score_prompt(caption, image_0_description, image_1_description):
#     '''
#     write a prompt to say that you are provided (caption, image_0_description, image_1_description) as input and your task is to analyze if the caption is more related to image_0_description or image_1_description. return the output in a json format, with the following keys: analysis and category.
#     category = cat_1 if associated with image_1_description and cat_0 if associated with image_0_description. Additionally write the analysis why the image description belong to cat_0 or cat_1.
#     '''
#     prompt = "" # Original placeholder
#     return prompt
