# **Evaluating and Enhancing LLMs for Chemically Accurate Representation**
This repository contains the Python scripts and configuration files for the dissertation, "Evaluating and Enhancing Large Language Models for Chemically Accurate Representation of Physical Quantities using IUPAC standards" by Vincent Abraham Jacob.

## **Project Description**
This project investigates the capabilities of Large Language Models (LLMs) to accurately represent physical chemistry quantities in accordance with the standards set by the International Union of Pure and Applied Chemistry (IUPAC). A robust framework was established to benchmark open-source models of varying scales, including LLAMA 3 8B, Gemma:7b, Phi-3-mini, and Qwen2:7b. <br>

The study reveals that while base models possess strong baseline knowledge, they exhibit critical inconsistencies. To address these, a Retrieval-Augmented Generation (RAG) pipeline was implemented using the IUPAC Green Book as an authoritative knowledge source. The results demonstrate a complex and model-dependent relationship between RAG and performance. For smaller models like Phi-3, RAG provided a significant benefit, whereas for larger models like LLaMA 3, the improvement was modest. Strikingly, for the Qwen2:7b model, RAG consistently degraded performance. <br>

This research provides a reproducible framework for evaluating scientific LLMs and concludes that RAG is not a universal solution; its value is highly dependent on the base model's architecture and training. <br>

The core components of the project are:
- **Data Preprocessing**: The IUPAC Green Book was converted to Markdown and manually processed into 102 high-quality, semantically complete chunks.
- **RAG Pipeline**: A LangChain-based pipeline that uses a SciBERT embedding model and a FAISS vector store to retrieve relevant context from the Green Book to augment LLM prompts.
- **Benchmarking**: A suite of 90 questions across 8 categories to evaluate model performance on accuracy, fidelity to IUPAC standards, and hallucination rates.
- **Evaluation**: Scripts to systematically score model responses, comparing baseline performance to RAG-augmented performance. <br>


## **Files in this Repository**
- `README.md`: This file, providing an overview of the project.
- `config_hpc.yaml`: Configuration file for the HPC environment, model parameters, and data paths.questions.py: Contains the 90 benchmark questions used for evaluation.
- `vectorstore_final.py`: Script to build the FAISS vector store from cleaned data chunks using SciBERT embeddings.retriever.py: Defines the class for loading the vector store and retrieving document chunks.
- `llama_client_hpc.py`: A client for interacting with the LLM served via Ollama on an HPC cluster, with retry logic.pipeline.py: Integrates the retriever and the LLM client into a single RAG pipeline.- `evaluator.py`: Contains the logic for scoring model responses based on accuracy and IUPAC fidelity.
- `run_experiment.py`: The main executable script to run the entire benchmarking experiment. <br>

## **Setup and Usage**
To replicate the experiments, follow these steps:
1. **Prerequisites**
- Python 3.8+
- Access to an environment (like an HPC cluster) with GPU support, capable of running Ollama.
- The required Python packages. <br>

2. **Installation**
- Clone this repository:
    ```bash 
    git clone <your-repo-url>
    cd <your-repo-name>
    ```

- Install the required packages. Use the `requirements.txt` file with the following contents and install it using: 
    ```bash
    pip install -r requirements.txt
    ``` 

3. **Data Preparation**
- Obtain the IUPAC Green Book in a text-based format.
- Follow the preprocessing steps described in the dissertation (Appendix B) to create a cleaned JSON file of semantic chunks. Place this file at the path specified in `config_hpc.yaml` (e.g., `data/green_book_chunks_cleaned.json`).
- Download the SciBERT model files to a local directory (e.g., `models/scibert_scivocab_uncased`) to enable offline use on the HPC cluster. The `vectorstore_final.py` script references this local path.

4. **Running the Experiment**
- Update `config_hpc.yaml` to match your environment settings (model name, base URL for Ollama, data paths).
- Build the vector store by running the `vectorstore_final.py` script.
- Execute the main experiment script:
    ```bash
    python run_experiment.py
    ```
    This will run the evaluation pipeline, query the specified LLM (with and without RAG), score the results, and save the output.
    
## **Citation**
If you use this code or the findings from the dissertation, please cite:
*Jacob, V. A. (2024). Evaluating and Enhancing Large Language Models for Chemically Accurate Representation of Physical Quantities using IUPAC standards. MSc Dissertation, University of Southampton.*