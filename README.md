# Lip Reading Project

This is a beginner-friendly lip reading (visual speech recognition) project built in Python using:

- OpenCV for video reading and preprocessing
- NumPy for array handling
- TensorFlow/Keras for the CNN + LSTM model

The model takes a silent lip video and predicts a spoken word.

## Project Files

- [main.py](/Users/vikramshahi/Documents/project%20pbl/main.py): complete training and prediction pipeline in one file
- [train](/Users/vikramshahi/Documents/project%20pbl/train): balanced 1,000-video training subset
- [data](/Users/vikramshahi/Documents/project%20pbl/data): remaining uploaded GRID-style dataset
- [sample](/Users/vikramshahi/Documents/project%20pbl/sample): put test videos here for one-by-one prediction after training

## Dataset Format

Your uploaded dataset follows a GRID-style structure:

```text
data/
  s1_processed/
    bbaf2n.mpg
    ...
    align/
      bbaf2n.align
      ...
```

Each `.align` file contains the transcript tokens for the matching video.

This project currently trains on one chosen GRID word slot.

Default slot:
- `digit` -> predicts one of:
  `zero, one, two, three, four, five, six, seven, eight, nine`

## Environment Setup

A working environment has been prepared here:

```bash
/Users/vikramshahi/project_pbl_tf_env
```

Activate it with:

```bash
conda activate /Users/vikramshahi/project_pbl_tf_env
```

Then move into the project:

```bash
cd "/Users/vikramshahi/Documents/project pbl"
```

If TensorFlow shows Matplotlib/font cache warnings, run:

```bash
export MPLCONFIGDIR=/tmp/mpl
export XDG_CACHE_HOME=/tmp/.cache
```

## Training

Train on the balanced 1,000-video subset:

```bash
python main.py train --dataset train --grid-slot digit --epochs 5 --batch-size 8
```

What this does:

- loads videos from `train/`
- preprocesses frames to grayscale, resized, normalized tensors
- trains a CNN + LSTM model
- prints final validation accuracy
- does not save the model unless `--save-model` is provided
- predicts videos from `sample/` one by one after training

## Sample Prediction

Put one or more video files inside:

```bash
sample/
```

Then run training. After the final validation metrics, the script will print predictions like:

```text
video1.mpg -> predicted word: three (confidence: 0.8421)
video2.mpg -> predicted word: seven (confidence: 0.7314)
```

## Helpful Commands

Inspect the dataset:

```bash
python main.py inspect --dataset train --grid-slot digit --sample-limit 5
```

Train and also save the model:

```bash
python main.py train --dataset train --grid-slot digit --epochs 5 --batch-size 8 --save-model
```

Use a different sample directory:

```bash
python main.py train --dataset train --grid-slot digit --epochs 5 --batch-size 8 --sample-dir my_samples
```

## Notes

- Run the project with the prepared Python 3.10 environment, not the base Python 3.13 environment.
- `main.py` includes a runtime guard and will warn you if the wrong Python is used.
- The code is intentionally simple and kept in a single file for learning purposes.
