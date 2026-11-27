# Deep

Small CNN and ResNet18 training modes with validation checkpoint selection and held-out evaluation.

```bash
python -m venv .venv
# Activate the environment, then:
python -m pip install -r requirements.txt
python -m sceneclass
python -m unittest discover -s tests -v
```

`--data path.json` accepts the schema in `examples/input.json`.
`--output path.json` sets the report location (default: `results/report.json`).
Source: `sceneclass/core.py`; checks: `tests/`; inputs: `examples/`.

Default run trains the CNN on generated colors to verify the pipeline. For real data set `image_root` with `train/val/test/<class>/` folders. Modes: `cnn`, `frozen`, `partial`, `full`; set `pretrained: true` for ResNet transfer learning (downloads weights). Real Intel experiments and pretrained runs have not been executed. Random seeds are fixed, not a multi-seed benchmark.

The checked-in report is an executed demonstration, not a real-world benchmark.
Seed: 42 where randomness is used. Python 3.12.
