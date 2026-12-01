
# Revisiting Multi-Level Temporal Predictions for Sparse-Supervised Temporal Action Detection

<p align="left">
<a href="https://github.com/sming256/OpenTAD">
    <img src="https://img.shields.io/badge/Built%20on-OpenTAD-blue.svg" /></a>
<a href="https://github.com/sming256/OpenTAD/blob/main/LICENSE">
    <img src="https://img.shields.io/badge/License-Apache_2.0-blue.svg" /></a>
</p>

This repository contains a preliminary implementation of **Revisiting Multi-Level Temporal Predictions for Sparse-Supervised Temporal Action Detection**.

Our implementation is built upon [OpenTAD](https://github.com/sming256/OpenTAD), an open-source toolbox for temporal action detection.

## 📢 Release Status

This repository currently provides a partial implementation of our proposed framework.

The complete implementation, including detailed training scripts, experimental configurations, and trained model checkpoints, will be made publicly available in a future release.

- [x] Preliminary code release
- [ ] Complete training and evaluation pipeline
- [ ] Sparse-supervised experimental configurations
- [ ] Trained model checkpoints
- [ ] Detailed reproduction instructions

## 📖 Overview

We investigate sparse-supervised temporal action detection (TAD), where training videos may contain partial instance-level annotations or no annotations at all.

Our framework leverages complementary temporal predictions across different Feature Pyramid Network (FPN) levels to improve pseudo-annotation generation and detector training under incomplete supervision.

The proposed framework consists of three stages:

### 1. GT-only Training

An initial temporal action detector is trained using only the observed ground-truth (GT) annotations.

### 2. Multi-level Pseudo-annotation Generation

Pseudo-annotations are generated and refined using complementary predictions across FPN levels.

- Class-confidence contrast re-ranking
- Coarse-to-fine boundary refinement

### 3. Joint Training with Pseudo-annotations

The detector is jointly trained using observed GT annotations and generated pseudo-annotations.

- Frozen teacher guidance
- Consensus-guided regression
- Cross-level boundary alignment

Our approach exploits the multi-level predictions of the underlying detector without introducing additional trainable modules for pseudo-annotation refinement.

## 🌟 Model Zoo

### Models and Checkpoints from OpenTAD

Our implementation is based on OpenTAD, which provides various temporal action detection architectures, experimental configurations, and pretrained model checkpoints.

The following models and resources are provided by the original OpenTAD repository.

<table align="center">
  <tbody>
    <tr align="center" valign="bottom">
      <td><b>One Stage</b></td>
      <td><b>Two Stage</b></td>
      <td><b>DETR</b></td>
      <td><b>End-to-End Training</b></td>
    </tr>
    <tr valign="top">
      <td>
        <ul>
          <li><a href="https://github.com/sming256/OpenTAD/tree/main/configs/actionformer">ActionFormer (ECCV'22)</a></li>
          <li><a href="https://github.com/sming256/OpenTAD/tree/main/configs/tridet">TriDet (CVPR'23)</a></li>
          <li><a href="https://github.com/sming256/OpenTAD/tree/main/configs/temporalmaxer">TemporalMaxer (arXiv'23)</a></li>
          <li><a href="https://github.com/sming256/OpenTAD/tree/main/configs/videomambasuite">VideoMambaSuite (arXiv'24)</a></li>
          <li><a href="https://github.com/sming256/OpenTAD/tree/main/configs/dyfadet">DyFADet (ECCV'24)</a></li>
          <li><a href="https://github.com/sming256/OpenTAD/tree/main/configs/causaltad">CausalTAD (arXiv'24)</a></li>
        </ul>
      </td>
      <td>
        <ul>
          <li><a href="https://github.com/sming256/OpenTAD/tree/main/configs/bmn">BMN (ICCV'19)</a></li>
          <li><a href="https://github.com/sming256/OpenTAD/tree/main/configs/gtad">GTAD (CVPR'20)</a></li>
          <li><a href="https://github.com/sming256/OpenTAD/tree/main/configs/tsi">TSI (ACCV'20)</a></li>
          <li><a href="https://github.com/sming256/OpenTAD/tree/main/configs/vsgn">VSGN (ICCV'21)</a></li>
        </ul>
      </td>
      <td>
        <ul>
          <li><a href="https://github.com/sming256/OpenTAD/tree/main/configs/tadtr">TadTR (TIP'22)</a></li>
        </ul>
      </td>
      <td>
        <ul>
          <li><a href="https://github.com/sming256/OpenTAD/tree/main/configs/afsd">AFSD (CVPR'21)</a></li>
          <li><a href="https://github.com/sming256/OpenTAD/tree/main/configs/tadtr">E2E-TAD (CVPR'22)</a></li>
          <li><a href="https://github.com/sming256/OpenTAD/tree/main/configs/etad">ETAD (CVPRW'23)</a></li>
          <li><a href="https://github.com/sming256/OpenTAD/tree/main/configs/re2tal">Re2TAL (CVPR'23)</a></li>
          <li><a href="https://github.com/sming256/OpenTAD/tree/main/configs/adatad">AdaTAD (CVPR'24)</a></li>
        </ul>
      </td>
    </tr>
  </tbody>
</table>

Detailed configurations, benchmark results, and pretrained model checkpoints can be found in the corresponding folders of the original OpenTAD repository.

Please note that these models and checkpoints are provided as upstream resources and are separate from the experimental checkpoints of our proposed method.

### Model Checkpoints of Our Method

Our experiments use ActionFormer as the temporal action detector with a frozen VideoMAE-L backbone.

| Dataset | Feature Backbone | Detector | Checkpoints |
| :--- | :---: | :---: | :---: |
| THUMOS14 | VideoMAE-L | ActionFormer | Coming soon |
| ActivityNet-v1.3 | VideoMAE-L | ActionFormer | Coming soon |

The trained model checkpoints for our proposed method under different sparse-supervised settings will be released together with the complete training pipeline.

## 🛠️ Installation

Our implementation follows the environment setup of OpenTAD.

Please refer to [install.md](docs/en/install.md) for installation instructions and environment configuration.

Additional dependencies and implementation-specific setup instructions will be provided in a future release.

## 📝 Data Preparation

We conduct experiments on two temporal action detection benchmarks:

- THUMOS14
- ActivityNet-v1.3

Please refer to [data.md](docs/en/data.md) for dataset preparation, annotation files, pre-extracted video features, and directory organization.

Our experiments use pre-extracted features from a frozen VideoMAE-L backbone.

### Sparse-Supervised Settings

We consider both the quantity and distribution of observed annotations using two factors:

- **Annotation Ratio:** The proportion of observed action instances among all training action instances.
- **Zero-Annotation Video Ratio:** The proportion of training videos without any observed action annotations.

The experimental settings are summarized below.

| Dataset | Annotation Ratio (%) | Zero-Annotation Video Ratio (%) |
| :--- | :---: | :---: |
| THUMOS14 | 8 | 0 / 25 / 50 |
| THUMOS14 | 16 | 0 / 25 / 50 |
| THUMOS14 | 32 | 0 / 25 / 50 |
| ActivityNet-v1.3 | 8 | 88 / 92 |
| ActivityNet-v1.3 | 16 | 76 / 84 |
| ActivityNet-v1.3 | 32 | 52 / 68 |

Detailed annotation sampling procedures and experimental configurations will be provided in a future release.

## 🚀 Usage

Our framework follows a three-stage procedure:

1. Train an initial detector using observed GT annotations.
2. Generate pseudo-annotations using multi-level temporal predictions.
3. Jointly train the detector using observed GT and generated pseudo-annotations.

The current repository provides a partial implementation of the proposed framework.

Detailed training and evaluation scripts, experimental configurations, and step-by-step instructions for reproducing our results will be made publicly available in a future release.

For general training and evaluation instructions of the underlying framework, please refer to [usage.md](docs/en/usage.md).

## 🤝 Acknowledgements

Our implementation is built upon the following open-source projects:

- [OpenTAD](https://github.com/sming256/OpenTAD)
- [ActionFormer](https://github.com/happyharrycn/actionformer_release)
- [VideoMAE](https://github.com/MCG-NJU/VideoMAE)

We sincerely thank the authors and contributors of these projects for making their code, pretrained models, and other resources publicly available.

## 📄 License

The underlying OpenTAD code is licensed under the Apache License 2.0.

Please refer to the [LICENSE](LICENSE) file for licensing information.
