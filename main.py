"""CLI entrypoint: run configured model experiments via YAML files.

Usage: python main.py --config config/....yaml
"""

import argparse
import importlib
import yaml
from utils.env import load_env

# Step 1: Load YAML Configuration
def load_config(config_path):
    """
    Load a YAML configuration file.
    """
    with open(config_path, "r") as file:
        return yaml.safe_load(file)

# Step 2: Dynamically Load and Execute Model Functions
def load_and_execute(module_name, function_name, parameters):
    """
    Dynamically load a function from a module and execute it.
    
    Args:
        module_name (str): The module to load (e.g., 'models.visual_concepts_multi_test').
        function_name (str): The function to execute.
        parameters (dict): Parameters to pass to the function.
    """
    try:
        # Dynamically import the module
        module = importlib.import_module(module_name)
        # Get the function from the module
        func = getattr(module, function_name)
        # Execute the function with parameters
        return func(**parameters)
    except (ImportError, AttributeError) as e:
        raise ImportError(f"Failed to load or execute {function_name} from {module_name}: {e}")

# Step 3: Main Execution
def main():
    # Argument parser for specifying the YAML file
    parser = argparse.ArgumentParser(description="Run a model script with a configuration file.")
    parser.add_argument(
        "--config", 
        required=False, default="config/bongar-ow/bongard_ow_multi_test.yaml",
        help="Path to the YAML configuration file (e.g., config/visual_concepts_multi_test.yaml)"
    )
    args = parser.parse_args()

    # Load and validate environment variables
    load_env(required_keys=["OPENAI_API_KEY"])

    # Load the specified YAML configuration
    config = load_config(args.config)

    # Extract configuration details
    module_name = config["model"]["module"]  # e.g., 'models.visual_concepts_multi_test'
    function_name = config["model"]["function"]  # e.g., 'test_visual_concepts'
    parameters = config["model"]["parameters"]  # Function-specific parameters

    # Execute the function dynamically
    print(f"Running {function_name} from {module_name} with parameters: {parameters}")
    try:
        result = load_and_execute(module_name, function_name, parameters)
        print(f"Execution complete. Result: {result}")
    except Exception as e:
        print(f"Error during execution: {e}")


if __name__ == "__main__":
    main()
