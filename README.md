# **Visual Concepts Analysis Framework**

This project provides a modular framework for analyzing visual concepts using VLMs, supporting multiple scripts and configurations for flexible experimentation and testing.  

---

## **Project Structure**

### **Directories**
- **`models/`**: Contains the main scripts for visual concepts analysis.  
- **`config/`**: Stores YAML configuration files for each script.  
- **`datasets/`**: Contains dataset scripts and related files.  
- **`output/`**: Stores the results of model analysis.  
- **`env/`**: Environment variables for API keys and other sensitive data (not included in the repository).  

### **Main Files**
- **`main.py`**: Entry point for running any model script with a corresponding YAML configuration file.  
- **`config/*.yaml`**: Configuration files specifying the model script, function to run, and parameters.  

---

## Files & key functions

Below are the important files and the most-used functions so you (and contributors) can find where behaviour lives.

- `main.py`
   - load_config(config_path): loads a YAML configuration file.
   - load_and_execute(module_name, function_name, parameters): dynamic import + execution helper.
   - main(): CLI entrypoint; calls `load_env(...)`, loads the YAML and runs the configured function.

- `utils/env.py`
   - load_env(required_keys=None, dotenv_path=None): loads `.env` (defaults to `env/.env`) and validates required keys (e.g., `OPENAI_API_KEY`).

- `dataset/` (dataset loaders)
   - Each dataset module (for example `dataset/bongard_hoi.py`, `dataset/bongard_openworld.py`) exposes a `read_sample(json_path, test_id, m, n)` function used by model scripts to convert the JSON metadata into ordered image paths and sample metadata.

- `data/` (json metadata + raw dataset references)
   - `data/Bongard_HOI/*.json` and `data/Bongard_openworld/*` contain the test/train metadata used by dataset loaders. These JSONs list image paths, test ids and categories.

- `config/`
   - Holds YAML configurations grouped by dataset/task. Subfolders include `bongard-hoi/`, `bongard-ow/`, `winoground/`, and `eval-bongard-ow-description/`. Each YAML specifies `model.module`, `model.function` and `model.parameters` to run with `main.py`.

- `prompts/` (prompt templates)
   - `prompts/natural/` contains prompt-building functions used by the LLM helpers (for example `visual_concept_prompt` and `visual_concept_test_prompt`).

- `models_natural/` (model scripts / experiments)
   - `vc_multi.py` exposes high-level experiment functions such as:
      - `test_visual_concepts(...)` — orchestrates dataset reading and calls `process_samples`.
      - `process_samples(...)` — iterates samples, calls the LLM inference helpers and writes results.
      - `generate_multi_img_visual_analysis(...)` — sends the prompts + images to the LLM helper functions.
   - Other files implement single-image experiments and Winoground-style evaluations.

- `models_eval_descrip/`
   - Scripts to evaluate description outputs and compute final metrics (used for specific evaluation runs).

- `eval/` (analysis scripts)
   - `analyze_bongard_hoi.py`, `analyze_bongard_ow.py`, `analyze_winoground.py` — post-processing and result analysis scripts that read outputs and compute metrics/visualizations.

- `utils/`
   - `utils/llm_multi.py` and `utils/llm_single.py` — wrappers that send prompts and images to the configured LLM client.
   - `utils/common.py` — shared helpers (parsing, extraction, formatting).

This map should help you locate where to change behavior: configs live under `config/`, data metadata under `data/`, dataset readers under `dataset/`, prompts under `prompts/`, model experiments under `models_natural/`, and analysis scripts under `eval/`.

## **Getting Started**

### **Prerequisites**
- Python 3.8+  
- OpenAI API key  
- Dependencies (install via `requirements.txt`)  

### **Setup**
1. **Clone the repository:**
   ```bash
   git clone https://github.com/vaishnavmohit/Perception-Reasoning-VLM.git
   cd cognitive-paradigm-vlm
   ```
2. **Set up a virtual environment:**
   ```bash
   python3 -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```
3. **Install dependencies:**
   ```bash
   # install from the repository root requirements.txt
   pip install -r requirements.txt
   # some contributors keep a secondary requirements file under env/; if so, adjust accordingly
   ```
4. **Set up environment variables:**
   - Create an `.env` file inside the `env/` directory.
   - Add your OpenAI API key:
     ```
     OPENAI_API_KEY=your_api_key_here
     ```

---

## **How to Use**

### **Running a Model Script**
1. Choose the appropriate YAML configuration file from the `config/` directory.
2. Run the main script with the selected configuration file:
   ```bash
   python main.py --config config/visual_concepts_multi_test.yaml
   ```
   - This dynamically loads and executes the function specified in the configuration file.  

   ### **Running in Docker**

   Build the image from the project root (this repo includes a `Dockerfile`):

   ```bash
   docker build -t perception-vlm:latest .
   ```

   Run the container and pass the config and required environment variables (example):

   ```bash
   docker run --rm -it \
      -v "$(pwd)":/app \
      -e OPENAI_API_KEY="your_api_key_here" \
      perception-vlm:latest --config config/bongard-hoi/bongard_hoi_multi_template.yaml
   ```

   Notes:
   - The container image runs `python main.py` by default; pass `--config` as you would locally.
   - Provide `OPENAI_API_KEY` via `-e` or mount an `.env` file (for example `-v "$(pwd)/env/.env":/app/env/.env`).
   - The included Dockerfile is CPU-only. For GPU use, switch to a CUDA base image and pass GPUs to Docker (e.g., `--gpus`).

### **Running SVRT examples:**
```
./run_all_svrt.sh MODEL_NAME
```

### **Adding a New Script**
1. Place your new script in the `models/` directory.  
2. Create a corresponding YAML configuration file in the `config/` directory.  
3. Update the `module` and `function` fields in the YAML file to match the new script and function.  

---

## **Example Configuration**

### `config/visual_concepts_multi_test.yaml`

```yaml
model:
  module: "models.visual_concepts_multi_test"
  function: "test_visual_concepts"
  parameters:
    image_path: "/path/to/images/"
    json_path: "/path/to/json/file.json"
    output_base_dir: "/path/to/output/"
    num_samples: 100
    m: 6
    n: 6
    model: "gpt-4"
    temperature: 0
    max_tokens: 3000
    num_ctx: 8196 # context window
```

---

## **Folder Structure**

```
├── models/
│   ├── visual_concepts_multi_test.py
│   ├── visual_concepts_single.py
│   └── ...
├── config/
│   ├── visual_concepts_multi_test.yaml
│   ├── visual_concepts_single.yaml
│   └── ...
├── datasets/
│   ├── dataset.py
│   ├── dataset_metadata.py
│   └── ...
├── output/
│   ├── results/
│   └── ...
├── env/
│   ├── .env
│   └── ...
├── main.py
├── requirements.txt
├── .gitignore
├── README.md
```

---

## **Contributing**

1. Fork the repository.  
2. Create a feature branch:  
   ```bash
   git checkout -b feature-name
   ```
3. Commit your changes:  
   ```bash
   git commit -m "Add new feature"
   ```
4. Push to the branch:  
   ```bash
   git push origin feature-name
   ```
5. Submit a pull request.  

---

## **Models**
- Mistral: Size limit of 1024x1024, in multi image scenario can handle 8 images

---

## **License**

This project is licensed under the MIT License. See the `LICENSE` file for details.  

---

## Pushing this repository to GitHub

Before you push, make sure you do not commit secrets or large binary results. Recommended steps:

- Add any credentials or keys to `env/.env` and keep `env/.env` listed in `.gitignore` (an example is provided at `env/.env.example`).
- Remove or archive large result files (for example, `results/` or `.xlsx` files). If you need to keep large files, consider using Git LFS.

Quick commands to initialize and push this project from your local machine (run these from the project root):

```bash
# initialize git repository (skip if already a git repo)
git init

# add a sensible initial commit
git add .
git commit -m "Initial commit: project import"

# create a new GitHub repo in your account (use the web UI or gh cli). Then add the remote, for example:
git remote add origin https://github.com/<your-username>/<your-repo>.git

# push main branch (create main if needed)
git branch -M main
git push -u origin main
```

If your repository contains large files, install and use Git LFS before pushing (https://git-lfs.github.com/).

If you want, I can also create a simple GitHub Actions workflow for tests or add a LICENSE if missing.