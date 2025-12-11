VLFit: A Vision–Language Benchmark for Fit-in Constraint Spatial Reasoning
==========================================================================

VLFit is a benchmark for evaluating vision–language models on fit-in constraint spatial reasoning tasks.

Dataset
-------

![VLFit dataset](assets/dataset.jpg)

[Dataset Here](https://drive.google.com/drive/folders/1_tEI7HKHW5hW7UJXeIwpCrbuuCzg0C-b?usp=sharing)

Installation & Benchmarking
---------------------------

1. Create and activate a Python environment.
2. Install the dependencies required by `evaluate.py`.
3. Make sure you have an OpenRouter API key (e.g., saved in `api.key` as used by `evaluate.py`), then run the benchmark evaluation (add `--model MODEL_NAME` to change the vision–language model):

   ```bash
   python evaluate.py
     --model anthropic/claude-3-5-sonnet-20241022
   ```

VADAR
-----

VLFit can be used together with VADAR for additional spatial reasoning analysis:

- VADAR repository: https://github.com/damianomarsili/VADAR
- Install and configure VADAR by following the instructions in that repository before integrating its metrics into `evaluate.py` or downstream analysis scripts.

   ```bash
      cd VADAR/
      python evaluate.py --annotations-json data/[DATASET_NAME]/annotations.json --image-pth data/[DATASET_NAME]/images/
   ```