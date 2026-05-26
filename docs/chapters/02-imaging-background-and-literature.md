# Chapter 2: Imaging Background and Literature

## MRI and PET

Magnetic Resonance Imaging (MRI) uses magnetic and radiofrequency signals to produce anatomical images. Common MRI sequences include T1-weighted, T2-weighted, and FLAIR images, each emphasizing different tissue properties. PET imaging uses radiotracers to capture functional or metabolic activity, making it valuable in oncology, neurology, and cardiovascular assessment. [4], [5]

## Cross-modality synthesis

Cross-modality medical image synthesis converts one imaging modality into another. Related work has explored PET estimation from CT, MRI-to-PET translation, MRI contrast synthesis, and multimodal registration or segmentation. The report cites FCN and GAN approaches for PET estimation from CT [6], synthetic PET generation from 3D MRI [7], MRI cross-modality translation using conditional GANs [10], and MedGAN for medical image translation tasks [11].

## MRI-to-PET prior work

The project is especially connected to prior MRI-to-PET synthesis studies. Jung et al. investigated inferring PET from MRI using pix2pix [3]. Other cited approaches include diffusion-based PET synthesis [13], joint diffusion attention models for PET synthesis from MR images [14], sketcher-refiner adversarial training for demyelination prediction [15], and GLA-GAN for MRI-to-PET translation in Alzheimer’s-related multimodal diagnosis [16].

## Why this matters

The literature suggests that image-to-image translation can learn relationships between anatomical input and functional target modalities. This project builds on that idea through a two-stage pipeline: first synthesize a PET-like image from MRI, then enhance the synthesized output through a super-resolution network. [3], [23]
