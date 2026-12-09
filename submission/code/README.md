# Image description generation

Run the commands below from the folder containing `code/` and `model/`. Set `DATA` to the extracted course folder, the directory that contains `Training/`, `Validation/`, and `Test/`. Python 3.12 and the package versions in `requirements.txt` were used on Linux. The original runs used NVIDIA RTX PRO 6000 Blackwell GPUs. Each command below uses one GPU. Independent experiments used separate GPUs.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r code/requirements.txt
export DATA=/path/to/AIAA2205Project
```

## Generate the submitted CSV

Prediction reads the checkpoint and JPEGs from the specified split. All network weights, the training vocabulary, caption bank and decoding settings are in the checkpoint. After installing the dependencies, prediction can run offline.

```bash
PYTHONHASHSEED=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python code/train_and_predict.py predict \
  --data "$DATA" --checkpoint model/final_model.pt --split Test \
  --out reproduced/test_predictions.csv --device cuda --image-batch 80 --batch 24 --workers 6
```

The program sorts JPEG filenames, uses their stems as IDs, and writes a UTF-8 CSV. Match the batch sizes above for the closest numerical reproduction. For a CPU or a smaller GPU, use `--image-batch 2 --batch 2 --workers 0` and select `--device cpu` or `--device cuda`. Full-split CPU inference is compute-intensive. Each device and math-library version can round floating-point scores differently near a tie.

## Evaluate on the labeled validation split

```bash
python code/train_and_predict.py predict --data "$DATA" --checkpoint model/final_model.pt \
  --split Validation --out reproduced/validation.csv --device cuda --image-batch 80 --batch 24 --workers 6
python code/score_csv.py --data "$DATA" --predictions reproduced/validation.csv \
  --details reproduced/validation_scored.csv
```

The scorer matches filename stems to references, attention-mask mean-pools the course's local all-MiniLM-L6-v2 vectors, normalizes them and averages the paired cosine scores. The teacher models in the training scripts are course-trained caption or matching models. The frozen course text evaluator is loaded only for validation scoring.

## Rebuild from the training data

```bash
python code/train_and_predict.py train --data "$DATA" --work "$PWD/retraining" --list
python code/train_and_predict.py train --data "$DATA" --work "$PWD/retraining" --resume
```

The first command prints the ordered commands for this model. The second downloads the pinned image-only initializations, verifies their SHA-256 digests, caches spatial features, fits the required components and assembles `retraining/model/final_model.pt`. A working CUDA installation is required for this training pipeline. Keep temporary features and intermediate training checkpoints in a work directory with ample disk space. On restart, `--resume` skips completed steps whose recorded outputs are still present. The supplied checkpoint allows prediction without this training pass. We ran the individual training stages during development. The release check repeats inference from the supplied weights. A second complete training run from a fresh work directory has not been compared for bitwise identity.

`training_steps.json` records the training commands, seeds or script defaults, and expected checkpoints. `selected_recipe.json` specifies the visual inputs, trained heads, quantization, and decoding parameters used at assembly. `vision.py` handles the visual encoders and aligned views, `caption.py` defines the vocabulary and autoregressive model, and `risk.py` implements final sentence selection. The training scripts process training labels by image ID. Validation images can be encoded for evaluation while fitting uses only the training arrays.

## Independent verification

See [the independent inference check](REPRODUCIBILITY.md) for the complete Windows/laptop results, smaller-GPU commands, and the remaining Test-caption differences. The reported original validation score and the independently reproduced score are distinguished there.
