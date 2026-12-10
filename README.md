# S2A
Code repository for our paper: **S2A: Semantic-to-Spatial Alignment for Alignment-Free RGB-T Salient Object Detection**.

📄 Paper:https://arxiv.org/pdf/2609.27413

## Method

<div align="center">
  <img src="fig/S2A.png" width="90%" alt="S2A overall framework">
</div>


## Results

📌 Predicted saliency maps (ours):https://pan.baidu.com/s/1F0vsEdfk2LPweYIigwICHQ 提取码: YLGY 

🧩 Model checkpoints:https://pan.baidu.com/s/1I5ztU4q_OJqcKIhj-rf-PA 提取码: LJXH 


## Usage

### Requirements
- Prepare standard RGB-T SOD datasets for training and testing.
- Download the pretrained backbone parameters.
- Organize dataset and pretrained model directories.
- Create directories for experiments and checkpoints.
- Install PyTorch via `conda`: `torch==1.12.0`, `torchvision==0.13.0`
- Install other packages:
  ```bash
  pip install -r requirements.txt


