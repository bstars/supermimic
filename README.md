# SuperMimic

This is a learning-purposed from-scratch reimplementation of [SuperMimic](https://arxiv.org/abs/2610.28480). This implement basic functionalities and some alternative design choices with enough reference and comments/documents. Some minor things still in progress, including additional comments/documents comparing to the official code.

**Huge thanks to GPT-6.3 Astra for explaining and finding reference code.** 
<p align="center">
  <img src="GPT-Astra.gif" alt="SuperMimic Demo" width="120">
</p>

## 1. Download and Preprocess Dataset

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
which interpolate 30 FPS LAFAN dataset into 50 FPS, and precompute  position, quaternion, linear velocity and angular velocity of all tracked bodies, saved as mat files, for later reward computation.

## 2. Training (Nvidia GPU required)
Train the actual model by running 
```python
python -m supermimic.trainer
```
The training takes **~55min on a RTX5080**. The final reward is **~42.5**. The trained model is saved to **`mimic.pth`**

This by default trains on only three motions: **`walk1_subject2`**,**`dance1_subject2`** and **`fight1_subject2`**, and 5000 frames for each motion. You can change this in **`trainer.py`**.


## 3. Visualizing a trained model

After training, visualize a trained model by running 
```python
python -m supermimic.visualize
```
<p align="center">
  <img src="supermimic.gif" alt="SuperMimic Demo" width="800">
</p>


## Some notes
- Size of wolrd model matters. A small model cannot accurately capture the dynamics and thus hurt the policy learning in imagined trajectoies.
- For similar reason, when training on a larger corpus of reference motion (e.g, when training on 3 reference motion compared to 1), the transition data covers a larger range, making the world model learning more robust and policy learning more effective in imagined trajectories.
- The differentiable forward kinematics contains bunch of small quaternion operations. It's worth compiling it. Though it's slower than [official code](https://github.com/HybridRobotics/mjlab_research/blob/main/src/mjlab/utils/forward_kinematics.py) (even with compilation), it's more readable and better for learning purpose.
- About $\lambda$-return. SuperMimic computes $K$-step bootstrapped value $\sum_{k=0}^{K-1} \gamma_k r_k + \gamma^K V(s_K)$ (reward multiplied by termination probability) intead of $\lambda$-return. My guess is: $\lambda$-return is a way to balance bias/variance introduced in trajectory stochasity, but in SuperMimic both policy and world model are deterministic, so there's no stochasity in trajectory. As long as world model is accurate enough, $K$-step bootstrapped value is a good estiamte.
