# Final image-description checkpoint

`final_model.pt` is the checkpoint that generated the accompanying test predictions. It contains 4 course-trained caption heads, the image encoders, trained caption scorers, a 1,417-entry training vocabulary, and a tokenized training-caption bank. The visual initialization combines image-only DINOv2 and DINOv3. The source revisions of pretrained image weights are in `code/rebuild.py`. Corresponding license texts are included in this directory.

| Check | Value |
| --- | --- |
| Checkpoint size | 182,345,621 bytes |
| Checkpoint SHA-256 | `e3169bf91b073cb5becc14a6f81955aa13bbd5e9dcb1559750d3ecf57828042d` |
| Test CSV SHA-256 | `709bb97d29cc5aa7c76d6d57a59bb4d397c5597e59e636063b189dccfb960346` |
| Search | Beam width 8, 192 sampled descriptions per image |
| Validation mean cosine | 0.74355245 over 2,500 images |

## Offline inference

From the submission root, with the course archive extracted and the dependencies installed, run the following command. Use the same settings for both prediction passes to compare the CSV checksum on a matching GPU and software stack.

```bash
PYTHONHASHSEED=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python code/train_and_predict.py predict \
  --data /path/to/AIAA2205Project --checkpoint model/final_model.pt \
  --split Test --out reproduced/test_predictions.csv --device cuda \
  --image-batch 80 --batch 24 --workers 6
```

The loader restores quantized matrices before encoding the images. Predictions require the input JPEGs and the checkpoint. To validate, use `--split Validation` and score the resulting CSV with `code/score_csv.py`. See `code/README.md` for CPU execution and training.

## Visual model attribution

Built with DINOv3. The visual weights were fine-tuned, quantized, or both for this project. The original checkpoints are [DINOv2-B](https://huggingface.co/facebook/dinov2-base) and [DINOv3-B](https://huggingface.co/timm/vit_base_patch16_dinov3.lvd1689m).

## Independent verification

See [the independent inference check](../code/REPRODUCIBILITY.md) for the complete Windows/laptop results, smaller-GPU commands, and the remaining Test-caption differences. The reported original validation score and the independently reproduced score are distinguished there.
