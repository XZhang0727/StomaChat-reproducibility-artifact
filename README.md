# StomaChat Reproducibility Artifact

This repository provides a reproducible Python workflow for evaluating **StomaChat**, a retrieval-augmented question-answering system for ostomy and peristomal skin care.

The repository includes scripts for:

* preprocessing structure-preserving knowledge sources;
* building BGE-M3 + FAISS indexes for structure-preserving RAG;
* building Flat RAG baseline indexes with chunk sizes of 200, 300, and 500 characters;
* retrieving evidence passages;
* running MCQ evaluation with no-RAG, Flat RAG, structure-preserving RAG, section expansion, and reranking settings;
* performing validation-stage ablation and parameter sensitivity analyses;
* summarizing experimental results;
* comparing the final StomaChat system with four no-RAG LLM baselines;
* conducting paired MCQ statistical analyses using Cochran's Q test, exact McNemar tests, and Bonferroni correction.

## Repository structure

```text
StomaChat-reproducibility-artifact/
├── README.md
├── requirements.txt
├── .gitignore
├── .env.example
├── configs/
│   ├── final_stomachat_config.json
│   ├── ablation_config.example.json
│   └── model_api_config.example.json
├── data_examples/
│   ├── knowledge_base/
│   │   └── synthetic_knowledge_base.md
│   ├── sample_case_questions.jsonl
│   └── sample_mcq_questions.jsonl
└── src/
    ├── 01_preprocess_knowledge_base.py
    ├── 02_build_vector_index.py
    ├── 02b_build_flat_index.py
    ├── 03_retrieve_context.py
    ├── 04_run_mcq_evaluation.py
    ├── 05_run_sensitivity_analysis.py
    ├── 06_summarize_results.py
    ├── 07_run_final_model_comparison.py
    └── 08_analyze_mcq_statistics.py
```

## Data availability

The original copyrighted Chinese-language reference materials and the full internal evaluation datasets are not redistributed in this repository.

Instead, this repository provides executable code, configuration files, and synthetic example data following the same schema as the internal study data.

This repository is intended to reproduce the evaluation workflow using synthetic or user-provided data. Aggregate experimental results are reported in the manuscript and supplementary tables.

## Evaluation design

The validation-stage ablation experiment compared the following retrieval settings:

1. no-RAG baseline;
2. Flat RAG with chunk size = 200 characters;
3. Flat RAG with chunk size = 300 characters;
4. Flat RAG with chunk size = 500 characters;
5. structure-preserving RAG without section expansion;
6. structure-preserving RAG with section expansion;
7. structure-preserving RAG with section expansion and reranking.

The best-performing architecture was **structure-preserving RAG with section expansion**.

After the architecture was selected, parameter sensitivity analyses were performed for:

* `top_k` values of 1, 3, 5, and 10;
* similarity thresholds of None, 0.5, 0.6, and 0.7;
* generation temperatures of 0.0, 0.3, and 0.9, with three repeated runs for each temperature.

The final StomaChat configuration used:

```text
Structure-preserving RAG + section expansion
BGE-M3 embedding
FAISS IndexFlatIP over L2-normalized embeddings
top_k = 10
candidate_top_k = 10
threshold = None
temperature = 0.0
reranker = No
```

The final MCQ model comparison included:

1. StomaChat final system;
2. DeepSeek-V4-Pro without RAG;
3. Gemini-2.5-Flash without RAG;
4. ChatGPT-4o without RAG;
5. Qwen-Max without RAG.

Because all five systems answered the same MCQ test set, paired statistical analyses were performed using Cochran’s Q test followed by pairwise exact McNemar tests with Bonferroni correction.

## Environment setup

Python 3.10 or later is recommended.

```bash
pip install -r requirements.txt
```

Create a `.env` file based on `.env.example`:

```bash
cp .env.example .env
```

Then fill in your own API settings.

The evaluation scripts read model API settings from environment variables. For single-model examples, the generic variables are:

```text
LLM_API_KEY
LLM_BASE_URL
LLM_MODEL
```

For final five-model comparison, model-specific environment variables can be used:

```text
STOMACHAT_API_KEY
STOMACHAT_BASE_URL
STOMACHAT_MODEL

DEEPSEEK_API_KEY
DEEPSEEK_BASE_URL
DEEPSEEK_MODEL

GEMINI_API_KEY
GEMINI_BASE_URL
GEMINI_MODEL

CHATGPT_API_KEY
CHATGPT_BASE_URL
CHATGPT_MODEL

QWEN_API_KEY
QWEN_BASE_URL
QWEN_MODEL
```

Do not commit real API keys to the repository.

## Example workflow

### 1. Preprocess structure-preserving knowledge base

```bash
python src/01_preprocess_knowledge_base.py \
  --input_dir data_examples/knowledge_base \
  --output_dir outputs_example/nodes
```

### 2. Build structure-preserving vector index

```bash
python src/02_build_vector_index.py \
  --nodes_path outputs_example/nodes/knowledge_nodes.csv \
  --output_dir outputs_example/indexes/bge_m3_faiss
```

### 3. Build Flat RAG baseline indexes

```bash
python src/02b_build_flat_index.py \
  --input_dir data_examples/knowledge_base \
  --chunk_sizes 200 300 500 \
  --chunk_overlap 50 \
  --output_base_dir outputs_example/flat_rag
```

### 4. Test retrieval

```bash
python src/03_retrieve_context.py \
  --query "What should be considered when skin around a stoma becomes red and irritated?"
```

### 5. Run MCQ evaluation

No-RAG baseline:

```bash
python src/04_run_mcq_evaluation.py \
  --mode no_rag \
  --input_path data_examples/sample_mcq_questions.jsonl \
  --run_name example_no_rag
```

Final RAG setting:

```bash
python src/04_run_mcq_evaluation.py \
  --mode rag \
  --retrieval_mode section \
  --top_k 10 \
  --candidate_top_k 10 \
  --temperature 0.0 \
  --input_path data_examples/sample_mcq_questions.jsonl \
  --run_name example_rag
```

### 6. Run sensitivity analysis

```bash
python src/05_run_sensitivity_analysis.py --analysis all
```

### 7. Summarize validation results

```bash
python src/06_summarize_results.py
```

### 8. Run final five-model comparison

```bash
python src/07_run_final_model_comparison.py
```

### 9. Analyze MCQ statistics

```bash
python src/08_analyze_mcq_statistics.py
```

## Outputs

Example outputs are written to `outputs_example/` by default. These generated files are not intended to be committed to the public repository.

Typical output folders include:

```text
outputs_example/nodes/
outputs_example/indexes/
outputs_example/flat_rag/
outputs_example/eval/
outputs_example/summary_results/
outputs_example/final_model_comparison/
outputs_example/mcq_statistics/
```

## Notes

This repository focuses on the executable evaluation workflow, configuration files, and synthetic examples. The original copyrighted knowledge sources, full internal evaluation datasets, and raw model outputs are not redistributed.

Aggregate experimental results are reported in the manuscript and supplementary tables.