# Multimodal Fusion-Guided Diffusion Policy for Motion Planning in Unstructured Environments

## Installation Guide

### Prerequisites
- PyTorch version: 1.12.0+cu113

### Install CUDA-based KNN and Random Search Modules
These modules are from [RegFormer](https://github.com/IRMVLab/RegFormer):
```bash
cd src
cd fused_conv_random_k
python setup.py install
cd ../
cd fused_conv_select_k
python setup.py install
cd ../
```
### Install Diffusion Policy Package
```BASH
cd src/mdptest
git clone git@github.com:real-stanford/diffusion_policy.git
pip install -e diffusion_policy/
pip install diffusers==0.11.1 warmup-scheduler efficientnet-pytorch vit-pytorch
cd ../../
```
### Running Instructions
Clone this repository to your catkin workspace:
```BASH
cd catkin_ws/src
git clone https://github.com/xhy1599/M-DP.git
#Build and run the launch file
roslaunch ros_pointnet mdp.launch
```

Note on Self-collected Dataset (For Blind Review)
As stated in the abstract, we have collected a custom dataset to evaluate the proposed method in diverse real-world scenarios. In strict adherence to double-blind review policies, which prohibit any information that may reveal author identity, the custom dataset is not included in this submission.

The dataset will be made publicly available upon acceptance of the paper. The complete dataset, along with detailed documentation and download links, will be hosted on our GitHub repository.

We appreciate your understanding and can provide the dataset to reviewers upon request through the AC/SPC for verification purposes.

### Acknowledgments
This project is built upon the following open-source works:

[RegFormer](https://github.com/IRMVLab/RegFormer)
[NoMaD](https://github.com/robodhruv/visualnav-transformer.git)
[diffusion_policy](https://github.com/real-stanford/diffusion_policy.git)
