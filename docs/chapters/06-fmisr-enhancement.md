# Chapter 6: FMISR Enhancement Model

The second software model is a Fast Medical Image Super Resolution (FMISR) network. It is based on the idea of mapping lower-resolution medical image representations into enhanced outputs, building on SRCNN-style super-resolution concepts. [23]

## Purpose

The Pix2Pix model produces the initial PET-like image. FMISR is then used as a post-processing enhancement model to improve the synthesized PET-like output.

## Architecture summary

The report describes the FMISR model as including convolutional hidden layers, a mini-network block, batch normalization, PReLU activation, and sub-pixel convolution for upsampling. This creates a compact enhancement pipeline aimed at improving visual quality and reconstruction fidelity. [23]

## Loss function

The model uses a perceptual-style loss function, comparing image features rather than relying only on raw pixel differences. This is useful when visual similarity and anatomical structure matter more than exact pixel replication.

## Evaluation

The FMISR output was evaluated using Peak Signal-to-Noise Ratio (PSNR). The reported PSNR was **22.24 dB**. The report compared this with the referenced FMISR work, noting that the project result was reasonably close to the cited brain-scan benchmark. [23]
