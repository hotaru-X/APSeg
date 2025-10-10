# APSeg

Code for the paper "APSeg: Auto-Prompt Model with Acquired and Injected Knowledge for Nuclear Instance Segmentation and Classification".


## 🔧 Requirements

### Hardware

All experiments are conducted on a single NVIDIA V100 GPU (32GB).

### Create Conda Environment

You can create a new environment from the `environment.yml` file:

```shell
conda env create -f environment.yml
conda activate apseg
```

### Preparation of External Knowledge Encoding

You can download the query initialization encodings used in this paper from:  [link](https://drive.google.com/drive/folders/10cONZQZk4kof8_lmpk092R1ke_vHjzy5?usp=sharing)

Alternatively, you may design your own category knowledge and perform encoding using the text encoders of [CLIP](https://github.com/openai/CLIP) or [PLIP](https://github.com/PathologyFoundation/plip).


## 📑 Dataset

1. Prepare for [CoNSeP](https://www.sciencedirect.com/science/article/pii/S1361841519301045) and [PanNuke](https://arxiv.org/abs/2003.10778) datasets.
2. Run  `/segmentor/datasets/{dataset_name}/extract_data.py`  for data pre-processing.
3. The structure of the processed dataset is organized as shown in the example below.


```markdown
segmentor/datasets
├── consep
│   ├── extract_data.py
│   ├── test
│   └── train
├── consep_test_files.npy
└── consep_train_files.npy
datasets
├── consep
│   ├── test.json
└── └── train.json
   ```

## 🚀 Training

1. Edit the configuration file for the corresponding dataset inside the `/config/` directory. You will need to change the **key hyperparameters** and your **knowledge encoding path** within this file.
2. Training Command


```bash
 python main.py --config consep_c.py 
```

3. Train the SAM-based segmentor

   1. Download the [SAM](https://github.com/facebookresearch/segment-anything) pre-trained weights file.

   2. Place the weights file in the `segmentor/pretrained` directory.

   3. Train the segmentor.

      ```shell
       cd segmentor
       python main.py --config consep_h.py
      ```

## 🧪 Inference 

1. Prompt Generation command

```shell
python predict_prompts.py --config consep_c.py --resume {your_checkpoint_path}
```

2. Evaluate the segmentor

```shell
 python main.py --config consep_h.py  --eval  --resume {your_segmentor_checkpoint_path}
```

## Acknowledgements

This project is built upon the contributions of [SAM](https://github.com/facebookresearch/segment-anything)、[HoVerNet](https://github.com/vqdang/hover_net)、[PromptNucSeg](https://github.com/windygoo/PromptNucSeg).