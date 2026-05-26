# Chapter 4: Model Pipeline

The project uses a two-stage MRI-to-PET-like synthesis pipeline:

```text
T1 MRI + FLAIR MRI -> Pix2Pix cGAN -> Synthesized PET-like image -> FMISR -> Enhanced PET-like image
```

## Stage 1: Pix2Pix synthesis

The first stage is a Pix2Pix conditional GAN. It learns an image-to-image mapping from concatenated MRI inputs to PET-like outputs. Pix2Pix was selected because prior work has used it for MRI-to-PET inference, and because conditional GANs are well-suited for paired image translation problems. [3], [10], [22]

## Stage 2: FMISR enhancement

The second stage is a Fast Medical Image Super Resolution (FMISR) model based on a modified SRCNN-style architecture. Its role is to enhance the synthesized PET-like output from Pix2Pix and produce a sharper final output. [23]

## Hardware-oriented exploration

The broader project also explored hardware/localization concepts through FPGA, DSP Kit, and Raspberry Pi workflows. The intent was to examine localized processing pathways, since medical imaging workflows can be sensitive to privacy, compute constraints, and deployment environment limitations.
