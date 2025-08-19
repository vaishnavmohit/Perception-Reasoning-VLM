def visual_concept_prompt(m, n):
    try:
        if m < 0 or n < 0:
            raise ValueError(f"Invalid input: m and n must be non-negative. Received m={m}, n={n}.")
        
        if m > 0 and n > 0:
            prompt = f"""
                You are provided with {m + n} images: the first {m} samples are cat_2, the next {n} samples are cat_1. Analyze the common characteristics or patterns found in the cat_2 samples (positive samples: following some common rule) that distinctly separate them from the cat_1 samples (negative samples: it might not follow any possible rule). 
                Your task is to provide the rules that defines cat_2 samples. At the end, write "summary" of the rule identified in less than 20 words.
                Ensure that the json output is clear, well-formatted, and free of unnecessary explanations. Omit the ```json tags at the beginning and end of the page.
                """
        if n == 0:
            prompt = f"""
                You are provided with {m} images: {m} samples are cat_2. Analyze the common characteristics or patterns found in the cat_2 samples (positive samples: following some common rule) that distinctly separate them from negative samples which might not follow any possible rule. 
                Your task is to provide the rules that defines cat_2 samples. At the end, write "summary" of the rule identified in less than 20 words.
                Ensure that the output is clear, well-formatted, and free of unnecessary explanations. Omit the ``` tags at the beginning and end of the page.
                """
        return prompt
    
    except ValueError as e:
        print(f"Error: {e}")
        raise

# Define the visual analysis prompt
def visual_concept_test_prompt(m, n, summary):
    return f"""
    We are working with Bongard dataset where there are {m} image in the cat_2 and {n} images in the cat_1. Summary of the common characteristics or patterns found in the cat_2 samples (positive samples: following some common rule) that distinctly separate them from the cat_1 samples (negative samples: it might not follow any possible rule) is as follows: \n {summary}. 
    
    Your task is to ponder over the rule and provide your conclusion for the `test image` if it can be categorized as either "cat_1" or "cat_2".

    Ensure that the JSON output is clear, well-formatted, and free of unnecessary explanations. 
    Omit the ```json tags at the beginning and end of the page. The format of your output should be as follows:

    {{
    "Analysis": (Your analysis here)
    "Rule": (The distinguishing rule here)
    "Test Image": (Test image details)
    "Conclusion": (cat_1 or cat_2)
    }}
    """