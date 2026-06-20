DL-NLP Project: SST-2 Sentiment Analysis (RNN vs DistilBERT vs DistilBERT+LoRA)
===============================================================================

Overview
--------
This project trains and compares three models on the GLUE/SST-2 sentiment task:
1) A simple RNN baseline (from-scratch embeddings, vanilla RNN).
2) DistilBERT fine-tuned end-to-end for sentence classification.
3) DistilBERT + LoRA (parameter-efficient fine-tuning with rank=4).

Primary metric: F1-weighted on the validation split. Additional metrics: F1-macro, Accuracy.

Reproducibility
---------------
- Seed: 42 (PyTorch + CUDA if available).
- Max sequence length: 128 (covers >90% of SST-2 sentences with minimal truncation).
- Logging/Eval/Save every 420 steps (~5 checkpoints per epoch).

Getting Exact Requirements (versions) from Python
-------------------------------------------------

Colab (recommended):

Quickstart (Colab)
------------------
1. Open the notebook or create a new Colab notebook.
2. Enable GPU: "Runtime > Change runtime type > Hardware accelerator: GPU".
3. In the first cell, install dependencies (quiet mode is fine):


!pip -q install \
  torch \
  transformers \
  datasets \
  scikit-learn \
  numpy \
  peft \
  accelerate \
  evaluate \
  matplotlib


4. Import libraries and set seeds. Confirm GPU:


import torch, random, numpy as np
random.seed(42); np.random.seed(42); torch.manual_seed(42)

if torch.cuda.is_available(): torch.cuda.manual_seed_all(42)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print("Using device:", device)


5. Load SST-2 and tokenize with `distilbert-base-uncased`, padding/truncation to `max_length=128`.
6. Build DataLoaders for the RNN baseline; use Hugging Face Trainer for DistilBERT and DistilBERT+LoRA.


Training Recipes
----------------
RNN Baseline:
- Architecture: Embedding(size=300) → vanilla RNN(hidden=100) → Linear(2).
- Optimizer/Loss: Adam(lr=1e-3), CrossEntropyLoss().
- Epochs: 5.
- Data: use token IDs (from DistilBERT tokenizer) as inputs to the embedding; batch size 128 for train/val.


DistilBERT (Full Fine-Tuning):
- Model: "DistilBertForSequenceClassification.from_pretrained('distilbert-base-uncased', num_labels=2)".
- Key hyperparams: learning_rate=2e-5, weight_decay=0.01, max_length=128, epochs=5.
- Trainer args (core): per_device_train_batch_size=16, per_device_eval_batch_size=32, gradient_accumulation_steps=2, logging/eval/save every 420 steps, load_best_model_at_end=True, metric_for_best_model='eval_f1_weighted'.

DistilBERT + LoRA (Parameter-Efficient FT)
- Adapters: target modules ["q_lin","k_lin","v_lin","out_lin"], r=4, lora_alpha=16, lora_dropout=0.1, TaskType.SEQ_CLS.
- Freeze base weights; train adapters + classifier only.
- Same Trainer args/hyperparams as full FT.

Metrics and Selection
---------------------
- Report: F1-weighted (primary), F1-macro, Accuracy on validation (and to check the balance of the dataset).
- Selection: `metric_for_best_model='eval_f1_weighted'`, `greater_is_better=True`.
- Rationale: SST-2 is roughly balanced; accuracy is informative, Macro-F1 guards against residual skew.

Reproducing Reported Results (indicative)
-----------------------------------------
- RNN baseline (5 epochs): F1-weighted ~0.344; val loss ~0.69–0.72.
- DistilBERT full FT: best F1-weighted ~0.909; best val loss ~0.256–0.466.
- DistilBERT + LoRA (r=4): best F1-weighted ~0.889; best val loss ~0.274.
- Trainable fraction (LoRA): ~1.093% (739,586 / 67,694,596).
- Runtime note (5 epochs, same hardware/schedule): ~72 min (full FT) vs ~45 min (LoRA).


Files
-----
- `requirements.txt`: generated with exact versions used on Google Colab. 
- `README.txt`: this file.
