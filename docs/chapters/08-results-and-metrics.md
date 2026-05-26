# Chapter 8: Results and Metrics

The project evaluated both the synthesis and enhancement stages of the software pipeline.

## Pix2Pix result

The Pix2Pix model was evaluated using Structural Similarity Index Measure (SSIM). The reported SSIM was:

| Stage | Metric | Value |
|---|---:|---:|
| Pix2Pix MRI-to-PET-like synthesis | SSIM | 0.98 |

The report notes that the generated PET-like image closely resembled the real PET scan, while still retaining some structural and contrast differences.

## FMISR result

The FMISR-enhanced PET-like output was evaluated using Peak Signal-to-Noise Ratio (PSNR). The reported PSNR was:

| Stage | Metric | Value |
|---|---:|---:|
| FMISR-enhanced PET-like output | PSNR | 22.24 dB |

The report compared this result against the referenced FMISR brain-scan PSNR value and treated the result as satisfactory for an academic prototype. [23]

## Hardware result summary

The FPGA and DSP Kit workflows successfully demonstrated pattern-detection logic on brain scan imagery. The Raspberry Pi workflow demonstrated that the synthesis code could be hosted and run in a local Linux environment.

## Interpretation

These results support the feasibility of MRI-to-PET-like synthesis as an exploratory research direction. They do not prove diagnostic reliability or clinical substitutability. The report explicitly notes that PET-like scans cannot replace actual PET scans.
