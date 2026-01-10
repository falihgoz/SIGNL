# SIGNL: Spectral-Temporal Vision Graph Non-Contrastive Learning

# Installation

This code requires Python 3.9 or higher.

```bash
pip3 install torch==2.2.1 torchvision==0.17.1 torchaudio==2.2.1 --index-url https://download.pytorch.org/whl/cu121
pip3 install torch-cluster -f https://data.pyg.org/whl/torch-2.2.1+cu121.html
pip3 install -r requirements.txt
```

# Dataset

## ASVspoof 2021 DF

- Download `LA.zip` from ASVspoof 2019 for train and dev sets [here](https://datashare.ed.ac.uk/handle/10283/3336) and save it into `./datasets/ASVspoof2021DF/`
- Download all `.tar.gz` files for eval sets [here](https://zenodo.org/records/4835108) and save them into `./datasets/ASVspoof2021DF/`
- Download `DF-keys-full.tar.gz` for eval set [here](https://www.asvspoof.org/asvspoof2021/DF-keys-full.tar.gz) and save it into `./datasets/ASVspoof2021DF/`
- Run: `python ./datasets/ASVspoof2021DF/prepare_data.py`

## ASVspoof 5

- Request the dataset from [https://www.asvspoof.org/](https://www.asvspoof.org/)
- Save `flac_T.tar` and `flac_D.tar` into `./datasets/ASVspoof5/`
- Run: `python ./datasets/ASVspoof5/prepare_data.py`

## CFAD

- Download all CFAD's zip files from [here](https://zenodo.org/records/8122764) and save them into `./datasets/CFAD/`
- Unzip all files into the same folder `./datasets/CFAD/`
- Run: `python ./datasets/CFAD/prepare_data.py`

## InTheWild

- Download `release_in_the_wild.zip` [here](https://owncloud.fraunhofer.de/index.php/s/JZgXh0JEAF0elxa) and save it to `./datasets/InTheWild/`
- Run: `python ./datasets/InTheWild/prepare_data.py`

# Run

Perform pre-training and downstream training from scratch.

- **Pre-train the encoders**

  - Run command:

  ```bash
  python main.py --training_type encoder --dataset <dataset_name> --epoch <number_of_epochs>
  ```

  - Example:

  ```bash
  python main.py --training_type encoder --dataset CFAD --epoch 100
  ```

- **Downstream training**

  - Get the recently pre-trained encoder file under `./models/` (e.g., `encoder_W2VSIGNL_CFAD_ep100_bs96.ckpt`).
  - Start the downstream training:
  - Run command:

  ```bash
  python main.py --training_type classifier --dataset <dataset_name> --encoder <encoder_file_name> --epoch <number_of_epochs> --label_ratio <ratio_of_labeled_data>
  ```

  - Example:

  ```bash
  python main.py --training_type classifier --dataset CFAD --encoder encoder_SIGNL_CFAD_ep100_bs96.ckpt --epoch 100 --label_ratio 0.8
  ```

# Cite this work

```bibtex
@article{FEBRINANTO2026131056,
author = {Falih Gozi Febrinanto and Kristen Moore and Chandra Thapa and Jiangang Ma and Vidya Saikrishna},
title = {SIGNL: A label-efficient audio deepfake detection system via spectral-temporal graph non-contrastive learning},
journal = {Expert Systems with Applications},
volume = {307},
pages = {131056},
year = {2026},
issn = {0957-4174},
doi = {https://doi.org/10.1016/j.eswa.2025.131056},
url = {https://www.sciencedirect.com/science/article/pii/S0957417425046706},
}
```
