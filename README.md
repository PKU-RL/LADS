# Dicrete Latent Plans via Semantic Skill Abstractions

Code for paper "Discrete Latent Plans via Semantic Skill Abstractions" accepted by **ICLR 2025** [[PDF]](https://openreview.net/pdf?id=L66G39JrM4).

### Datasets

For LOReL dataset, first download the dataset from [LOReL](https://github.com/suraj-nair-1/lorel) repository. Then use `utils/h5py2pkl.py` to process the dataset, converting it from h5py to pickle. Finally, place the generated `.pkl` file into `data/lorel`.

For Kitchen dataset, the processed dataset can be downloaded from [here](https://drive.google.com/file/d/1AZBy5_7m4eL0a9stf2UI5TjtwXYNRj01/view?usp=share_link). Unzip the file and place the two `.pkl` files into `data/kitchen` and `data/kitchen_image` respectively. The state in the kitchen image dataset comprises 512-dimensional image embeddings from ResNet18 and 9-dimensional joint states of the robotic arm.

### Checkpoints

The LADS checkpoints can be downloaded from [here](https://drive.google.com/file/d/1TdiWvGMre-MdVARKMBoxxy6eUkoFXSG2/view?usp=share_link), including four checkpoints for LOReL with state observations, LOReL with image observations, Kitchen with state observations and Kitchen with image observations, respectively. To evaluate these checkpoints, you can run the script `./scripts/eval.sh`.

### Training

For training, please see `./scripts/train.sh`.

### Citation

If you find our work useful in your research and would like to cite our project, please use the following citation:

```latext
@inproceedings{jiang2025discrete,
  title={Discrete Latent Plans via Semantic Skill Abstractions},
  author={Jiang, Haobin and Wang, Jiangxing and Lu, Zongqing},
  booktitle={The Thirteenth International Conference on Learning Representations},
  year={2025}
}
```