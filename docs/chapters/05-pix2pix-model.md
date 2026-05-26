# Chapter 5: Pix2Pix Model

Pix2Pix is a conditional Generative Adversarial Network (cGAN) used for paired image-to-image translation. In this project, it maps MRI-derived input tensors to PET-like output images. [3], [22]

## Inputs and target

- **Input:** concatenated T1 MRI and FLAIR MRI slices
- **Target:** corresponding PET slice
- **Task:** supervised MRI-to-PET-like synthesis

## Generator

The generator follows a U-Net-style encoder-decoder architecture. The encoder extracts spatial features from the MRI input, while the decoder reconstructs the output image. Skip connections help preserve fine-grained structural information from the input, which is important for medical images. [3], [10]

## Discriminator

The discriminator learns to distinguish between real PET images and generated PET-like images conditioned on the MRI input. This adversarial setup encourages the generator to produce outputs that better resemble the target PET distribution. [11], [22]

## Loss functions

The report describes the generator loss as a combination of adversarial loss and L1 loss. The adversarial term pushes the output toward realism, while the L1 term encourages pixel-level closeness to the ground truth PET image.

## Evaluation

The Pix2Pix output was evaluated using Structural Similarity Index Measure (SSIM), a metric that compares image structure and contrast. The reported SSIM value for the project was **0.98**, indicating high structural similarity in the tested output images.
