# Scene Classification — CNN Baselines and ResNet18 Transfer Learning

A proposed comparative study of image-classification training strategies using Intel scene images. It is intended for practitioners deciding when pretrained features are sufficient and when updating the backbone is worth the additional training cost.

The main scenario is a controlled comparison of a small CNN trained from scratch with several ResNet18 adaptation regimes on the same labeled scene-classification task.

**Status: Concept — implementation is not included in this repository.** No dataset, training notebook, checkpoint, learning curve, or measured classification results are published.

## Proposed Experiment

| Candidate | Training strategy | Question |
| --- | --- | --- |
| Small CNN | Train all weights from scratch | What can a compact task-specific baseline learn? |
| ResNet18 feature extractor | Freeze a pretrained backbone; train a new classification head | How useful are fixed pretrained features? |
| ResNet18 partial fine-tuning | Train the head and later backbone layers | Does limited adaptation improve the tradeoff? |
| ResNet18 full fine-tuning | Update the entire pretrained network | Does broader adaptation justify its cost? |

## Proposed Workflow

1. Supply labeled scene images and document their provenance. Establish training, validation, and test partitions before model development; keep duplicate or closely related images within one partition.
2. Define a common image-loading and augmentation policy. Match normalization to the chosen pretrained weights, and apply random augmentation only during training.
3. Train each candidate under a documented budget. Record learning rates, frozen layers, trainable parameter counts, seeds, and checkpoint-selection rules.
4. Select checkpoints using validation data, then assess the selected candidates on the held-out test partition.
5. Compare accuracy, macro F1, per-class recall, confusion patterns, and training time. Retain learning curves to distinguish underfitting from unstable or excessive fine-tuning.

The comparison would use a compact training-and-reporting workflow. Frozen parameters and backbone evaluation behavior would be specified separately, because freezing weights alone does not define how normalization statistics behave.

## Illustrative Example

If two scene categories are frequently confused, the intended analysis would inspect representative errors and compare whether fine-tuning changes that pattern. A higher aggregate score would be considered alongside class-level behavior and training cost. This is a proposed analysis, not an observed result.

## Scope & Limitations

The concept concerns supervised scene classification, not detection or segmentation. Pretraining, augmentation, and optimization budgets can confound comparisons unless documented. A single split or seed would not establish a universal preference for one training regime. Dataset acquisition instructions and executable commands are omitted because no implementation is present.
