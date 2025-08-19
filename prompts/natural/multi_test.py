def visual_concept_test_prompt(m, n): 
    """
    Generates a visual analysis prompt.
    
    Args:
        m (int): Number of positive samples.
        n (int): Number of negative samples.
    
    Returns:
        str: The formatted prompt string.
    """
    return f"""
    You are provided with {m + n + 1} images: the first {m} samples are `cat_2`, the next {n} samples are `cat_1`, and the last image is the `test image`. 
    Analyze the common characteristics or patterns found in the `cat_2` samples (positive samples: following some common rule) that distinctly separate them from the `cat_1` samples (negative samples: it might not follow any possible rule). 
    Your task is to:
    
    1. Determine the rule or criterion that distinguishes the `cat_2` samples from the `cat_1` ones.
    2. Analyse the `test image` (last image).
    3. Provide your conclusion for the `test image` if it can be categorized as either `cat_1` or `cat_2` based on the analysis and the rule.

    Ensure that the JSON output is clear, well-formatted, and free of unnecessary explanations. 
    Omit the ```json tags at the beginning and end of the page. The format of your output should be as follows:

    {{
    "Analysis": (Your analysis here)
    "Rule": (The distinguishing rule here)
    "Test Image": (Test image details)
    "Conclusion": (cat_1 or cat_2)
    }}
    """

def visual_concept_test_prompt_shifted_image(m, n, pos_img, neg_img, test_img): 
    """
    Generates a visual analysis prompt.
    
    Args:
        m (int): Number of positive samples.
        n (int): Number of negative samples.
        pos_img (str): Name of the positive image.
        neg_img (str): Name of the negative image.
        test_img (str): Name of the test image.
    
    Returns:
        str: The formatted prompt string.
    """
    return f"""
    You are provided with {m + n + 1} images: {m} samples are `cat_2`, {n} samples are `cat_1`, and the one image is the `test image`. 
    Analyze the common characteristics or patterns found in the `cat_2` samples (positive samples {pos_img}: following some common rule) that distinctly separate them from the `cat_1` samples (negative samples {neg_img}: it might not follow any possible rule). 
    Your task is to:
    
    1. Determine the rule or criterion that distinguishes the `cat_2` samples from the `cat_1` ones.
    2. Analyse the `test image` ({test_img}).
    3. Provide your conclusion for the `test image` if it can be categorized as either `cat_1` or `cat_2` based on the analysis and the rule.

    Ensure that the JSON output is clear, well-formatted, and free of unnecessary explanations. 
    Omit the ```json tags at the beginning and end of the page. The format of your output should be as follows:

    {{
    "Analysis": (Your analysis here)
    "Rule": (The distinguishing rule here)
    "Test Image": (Test image details)
    "Conclusion": (cat_1 or cat_2)
    }}
    """