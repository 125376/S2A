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


### Requirements

1. 📦 Download the RGB-T SOD datasets:
   - Training: UVT20K (training split).
   - Testing: UVT20K (test split), UVT2000, un-VT5000,
     un-VT1000, and un-VT821.

2. 🧠 Download the pretrained Swin-B backbone weights
   (ImageNet-22K, 384 × 384 resolution).

3. 📁 Organize the datasets and pretrained weights in
   their corresponding directories.

4. 🗂️ Create directories for model checkpoints,
   training logs, and prediction maps.

5. 🧪 Install PyTorch and Torchvision with CUDA support.

6. 📦 Install the remaining dependencies:
   `pip install -r requirements.txt`.

7. 🔧 Configure the dataset paths and pretrained weight
   path in `options.py`.



## Acknowledgement

We gratefully acknowledge the following open-source projects
for their valuable resources:

- [Matlab-based Evaluation](https://github.com/jiwei0921/Saliency-Evaluation-Toolbox)
