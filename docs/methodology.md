# Methodology Summary

The project uses a two-stage model pipeline:

```text
T1 MRI + FLAIR MRI -> Pix2Pix cGAN -> PET-like synthesis -> FMISR -> Enhanced PET-like output
```

Pix2Pix performs paired MRI-to-PET-like image translation using a conditional GAN setup [3], [22]. FMISR then enhances the synthesized output using a modified SRCNN-style super-resolution network [23].

Additional proof-of-concept hardware work explored FPGA, DSP Kit, and Raspberry Pi pathways for local image processing and deployment-oriented experimentation.

See the chapter documentation in [`docs/README.md`](README.md) for the full report-derived notes.
