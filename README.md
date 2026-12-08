# S2A: Semantic-to-Spatial Alignment for Alignment-Free RGB-T Salient Object Detection

This repository provides the implementation of **S2A**, a semantic-to-spatial alignment framework for alignment-free RGB-T salient object detection (RGB-T SOD).

### Abstract

Alignment-free RGB-T salient object detection aims to identify salient objects from unregistered RGB and thermal image pairs without requiring costly pre-alignment. However, spatial misalignment breaks pixel-wise correspondence and may introduce feature contamination during cross-modal fusion.

To address this issue, we propose **S2A**, which follows a progressive semantic-to-spatial alignment paradigm. Instead of directly matching potentially misaligned features in the spatial domain, S2A first establishes reliable cross-modal semantic correspondence and subsequently recovers local spatial correspondence.

The proposed framework consists of three key modules:

- **Global-Guided Hierarchical Fusion (GGHF):** Exploits global semantic guidance to suppress background interference and refine hierarchical intra-modal features.
- **Alignment-Free Cross-modal Attention (AFCA):** Performs channel-wise cross-modal interaction to exchange complementary semantic information without relying on explicit spatial correspondence.
- **Spatial Deformable Cross-Attention (SDCA):** Predicts adaptive sampling offsets to recover fine-grained local spatial correspondence between RGB and thermal features.

Extensive experiments on five public RGB-T SOD benchmarks demonstrate the effectiveness of S2A under different degrees of spatial misalignment.
