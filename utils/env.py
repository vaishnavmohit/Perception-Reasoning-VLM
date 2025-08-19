"""Utility to load and validate environment variables for the project.

Place common env-loading logic here so other modules import the same behavior
instead of calling load_dotenv with different relative paths.
"""
from dotenv import load_dotenv
import os
from pathlib import Path


def load_env(required_keys=None, dotenv_path=None):
    """
    Load environment variables from a .env file and validate required keys.

    Args:
        required_keys (list[str]|None): list of environment variable names required.
        dotenv_path (str|Path|None): path to the dotenv file. If None, will try
            project-root `env/.env` relative to the repository root.

    Returns:
        dict: mapping of the environment variables requested (only keys present
              in required_keys are returned). If required_keys is None, returns {}.

    Raises:
        ValueError: if any required key is missing from the environment after loading.
    """
    # Resolve dotenv path: default to repo-root/env/.env
    if dotenv_path is None:
        repo_root = Path(__file__).resolve().parent.parent
        dotenv_path = repo_root / 'env' / '.env'
    load_dotenv(dotenv_path=str(dotenv_path))

    missing = []
    values = {}
    if required_keys:
        for key in required_keys:
            val = os.getenv(key)
            if not val:
                missing.append(key)
            else:
                values[key] = val
    if missing:
        raise ValueError(f"Missing required environment variables: {', '.join(missing)}")
    return values
