# Dataset

This directory stores the raw Go game records and derived artifacts required for the Go Player Prediction assignment. The files are large and subject to redistribution limits, so only this description is versioned.

Expected structure:
- `train_set/`: SGF training games used to build features.
- `test_set/`: Candidate SGF games used at inference time.
- `submission_sample.csv`: Template for submission formatting.

Populate these resources locally before running the pipelines in `training.py` or `src/`.
