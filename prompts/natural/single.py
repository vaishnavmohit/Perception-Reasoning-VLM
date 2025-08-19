# Define the visual analysis prompt
def visual_concept_prompt(): 
    """
    Generates a visual analysis prompt.
    
    Args:
    
    Returns:
        str: The formatted prompt string.
    """
    return """ 
            Carefully examine the provided image and identify all possible visual elements, organizing them into a detailed hierarchical structure. Start with broad categories and progress to more specific subcategories. This should cover everything visible in the image, ensuring no detail is overlooked. Structure your findings in a JSON format to enable easy comparison and synthesis of data from other images. This will help discern patterns, contexts, and rules valuable for identifying or understanding query images.

            Your hierarchy might encompass the following elements:

            1. **Scene/Environment**: Description of the overall setting depicted, such as urban, natural, indoor, or outdoor scenes.
            2. **Objects**: Define distinct items or entities present in the scene.
            - **Living Beings**: Animals, humans, or other biological entities.
                - Species or classification (e.g., dog, bird, human).
                - Characteristics (e.g., color, posture, movement).
            - **Inanimate Objects**: Both synthetic and natural elements.
                - Categories (e.g., vehicle, building, trees).
                - Properties (e.g., color, size, material, shape).
            3. **Activities**: Observable actions or interactions involving any objects or beings.
            - Specific descriptions of actions (e.g., walking, flying).
            - Participants involved in these actions.
            4. **Contextual Elements**: Environmental conditions and time markers, such as time of day or weather.
            - Detailed characteristics (e.g., cloudy, night, winter).
            5. **Visual Patterns**: Prominent colors, textures, and patterns that are visually significant.
            6. **Emotional Undertones**: Any emotional presence or expressions evident in the image.
            7. **Textual Information**: Any visible text within the image, including what it says and its visual style.
            8. **Summary**: A concise narrative summarizing the overall content and context of the image.

            Ensure that every aspect from the image is represented under these categories. The information should be presented in the following JSON format:

            {
            "Scene": {
                "Description": "..."
            },
            "Objects": {
                "Living Beings": [...],
                "Inanimate Objects": [...]
            },
            "Activities": [...],
            "Contextual Elements": {
                "Time of Day": "...",
                "Weather": "..."
            },
            "Visual Patterns": {
                "Dominant Colors": [...],
                "Textures": [...]
            },
            "Emotional Undertones": "..."
            "Textual Information": "..."
            "Summary": "..."
            }
            Ensure that the JSON output is clear, well-formatted, and free of unnecessary explanations. Omit the ```json tags at the beginning and end of the page.
            """

# --- IMPROVED PROMPT ---
# prompts/natural/single.py

# (Keep visual_concept_prompt as is)

# --- IMPROVED PROMPT ---
def visual_concept_activity_prompt():
    """
    Generates a visual analysis prompt focused on detailed activities and interactions,
    suitable for datasets like Winoground where subtle differences matter.

    Args:

    Returns:
        str: The formatted prompt string.
    """
    return """
            Carefully examine the provided image, focusing intently on the actions, interactions, and relationships between entities. Your goal is to produce a detailed, structured description in JSON format that captures the nuances often present in comparative image pairs like those in Winoground.

            Identify all visual elements and organize them hierarchically. Pay special attention to the 'Activities' and 'Spatial Relationships' sections as they define how entities relate to each other.

            Your hierarchy must encompass the following elements:

            1.  **Scene/Environment**: Describe the overall setting (e.g., park, kitchen, street).
            2.  **Objects**: Define distinct items or entities. Assign a unique simple ID (e.g., H1 for human 1, D1 for dog 1, T1 for table 1) to each distinct entity for cross-referencing.
                *   **Living Beings**: Humans, animals. Include species/type, key characteristics (color, clothing, posture, apparent age/gender for humans).
                    *   Example: `{ "id": "H1", "type": "human", "characteristics": ["adult male", "wearing blue shirt", "standing"] }`
                    *   Example: `{ "id": "H2", "type": "human", "characteristics": ["young child", "wearing red dress", "sitting"] }`
                *   **Inanimate Objects**: Furniture, vehicles, tools, natural elements. Include category, key properties (color, material, state).
                    *   Example: `{ "id": "B1", "category": "ball", "properties": ["red", "rubber", "on the ground"] }`
            3.  **Activities/Interactions**: Detail observable actions and interactions, as these define the dynamic **relationships** between entities. This section is critical. Be specific about **who (actor ID) is doing what (action) to whom (target ID)**.
                *   **Actor(s)**: Use the ID(s) of the entity/entities *initiating* or *performing* the action.
                *   **Action Description**: Describe the action precisely (e.g., "throwing", "kissing", "pointing at", "looking towards", "holding gently", "carrying", "hugging"). This describes the *nature* of the interaction/relationship.
                *   **Target(s)**: Use the ID(s) of the entity/entities *receiving* the action or being acted upon (if any). Clearly distinguish actor from target.
                *   **Manner/Context**: Add details about *how* the action is performed if visually evident (e.g., quickly, carefully, direction, tightly, gently). This adds nuance to the relationship.
                *   **Alternative Interpretations**: If an action is ambiguous, briefly note possible alternative interpretations.
                    *   Example 1 (Clear Interaction): `{ "actor_ids": ["H1"], "action": "hugging", "target_ids": ["H2"], "manner": "arms wrapped around child", "alternatives": null }`
                    *   Example 2 (Ambiguous): `{ "actor_ids": ["H1"], "action": "reaching towards", "target_ids": ["B1"], "manner": "arm extended", "alternatives": "Could be picking up or pointing at the ball" }`
                    *   Example 3 (Self-Action): `{ "actor_ids": ["D1"], "action": "running", "target_ids": [], "manner": "quickly across grass", "alternatives": null }`
            4.  **Spatial Relationships**: Describe key static positional **relationships** between entities using their IDs (e.g., 'on', 'under', 'next to', 'facing', 'left of', 'behind'). This captures how entities are situated relative to each other in the scene.
                *   Example: `{ "subject_id": "H1", "relationship": "standing next to", "object_id": "T1" }`
            5.  **Contextual Elements**: Time of day, weather, lighting conditions.
            6.  **Visual Patterns**: Dominant colors, textures.
            7.  **Emotional Undertones/Expressions**: Apparent emotions or facial expressions of living beings (use IDs).
            8.  **Textual Information**: Any visible text.
            9.  **Overall Summary**: A brief narrative summarizing the main event or state depicted in the image, referencing key entities by ID if helpful.

            Structure your findings strictly in the following JSON format. Use the assigned IDs consistently.

            {
                "Scene": {
                    "Description": "..."
                },
                "Objects": {
                    "Living Beings": [
                    // { "id": "H1", "type": "...", "characteristics": [...] }, ...
                    ],
                    "Inanimate Objects": [
                    // { "id": "T1", "category": "...", "properties": [...] }, ...
                    ]
                },
                "Activities": [
                    // { "actor_ids": ["ID_ACTOR"], "action": "...", "target_ids": ["ID_TARGET"], "manner": "...", "alternatives": "..." }, ...
                ],
                "Spatial Relationships": [
                    // { "subject_id": "ID1", "relationship": "...", "object_id": "ID2" }, ...
                ],
                "Contextual Elements": {
                    "Time of Day": "...",
                    "Weather": "...",
                    "Lighting": "..."
                },
                "Visual Patterns": {
                    "Dominant Colors": [...],
                    "Textures": [...]
                },
                "Emotional Undertones": "...",
                "Textual Information": "...",
                "Summary": "..."
            }

            Ensure the JSON is valid, clear, and contains no explanatory text outside the JSON structure itself. Omit the ```json markdown tags. Focus on objective visual details and the precise nature of interactions.
            """

def system_eval_prompt():
    return """
        You are an expert in visual reasoning and analysis, working with complex datasets such as the Bongard dataset. Your task is to analyze descriptions of images from two categories (cat_2 and cat_1) along with a test image, provided in JSON format. 

        The goal is to:
        1. Identify the **common characteristics or patterns** in the positive samples (cat_2) that distinctly separate them from the negative samples (cat_1).
        2. Derive a **clear and concise rule** that defines the positive samples.
        3. Apply this rule to the test image and categorize it as belonging to either cat_1 or cat_2.

        Ensure that the JSON output is clear, well-formatted, and free of unnecessary explanations. 
        Omit the ```json tags at the beginning and end of the page. The format of your output should be as follows:
        - Analysis: Provide a brief analysis of the distinguishing characteristics or patterns.
        - Rule: State the rule that separates cat_2 from cat_1.
        - Test Image: Analyze the test image based on the derived rule.
        - Conclusion: Clearly state whether the test image belongs to cat_1 or cat_2.

        Respond in the format provided, and avoid unnecessary explanations or text.
        """ 

def user_eval_prompt(all_image_specs, m, n):
    return f"""
        We are working with the Bongard dataset, which contains {m} images in cat_2 (positive samples) and {n} images in cat_1 (negative samples). These categories are defined as follows:
        - Cat_2: Positive samples that follow some common rule.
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

        Ensure that the JSON output is clear, well-formatted, and free of unnecessary explanations. 
        Omit the ```json tags at the beginning and end of the page. The format of your output should be as follows:

        {{
        "Analysis": (Your analysis here)
        "Rule": (The distinguishing rule here)
        "Test Image": (Test image details)
        "Conclusion": (cat_1 or cat_2)
        }}
        """