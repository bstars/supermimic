# SuperMimic

This is a learning-purposed from-scratch reimplementation of [SuperMimic](https://arxiv.org/abs/2610.28480). This implement basic functionalities with enough reference and documents. Some minor things (such at observation normalization, compilation, adaptive sampling) still in progress.

## 1. Download and preprocess data

First download LAFAN dataset to any directory by running the following python code

```python
from huggingface_hub import snapshot_download

local_dir = snapshot_download(
    repo_id="lvhaidong/LAFAN1_Retargeting_Dataset",
    repo_type="dataset",
    local_dir="./data/LAFAN1",
    local_dir_use_symlinks=False
)
print("Downloaded to:", local_dir)
```
also change the dataset directory in **`g1.py`**. 

Then preprocess and visualize the data by running 
```bash
python -m preprocess_data
```
which interpolate 30 FPS LAFAN dataset into 50 FPS, and precompute  position, quaternion, linear velocity and angular velocity of all tracked bodies for later reward computation.

## 2. Training
Train the actual model by running 
```python
python -m supermimic.trainer
```
The trained model is saved to **`mimic.pth`**

This by default trains on three motions: **`walk1_subject2`**,**`dance1_subject2`** and **`fight1_subject2`**. You can change this in **`trainer.py`**.

Note that the training requires a Nvidia GPU to run mjlab simulation for data collection, which is used for world model training.


## 3. Visualizing a trained model

After training, visualize a trained model by running 
```python
python -m supermimic.visualize
```