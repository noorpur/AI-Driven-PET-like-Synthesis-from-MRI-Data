# Chapter 10: Limitations and Future Work

## Limitations

The project used a relatively small dataset of 37 subjects. This is suitable for an undergraduate research prototype, but too small for clinical-grade validation. A larger and more diverse dataset would be necessary to evaluate generalization, reduce overfitting risk, and assess reliability across populations. [24]

The generated images are PET-like outputs, not true PET scans. The report explicitly concludes that the synthetic images cannot replace actual PET scans. They should be considered exploratory outputs for research and learning.

## Future work

The report identifies several directions for improvement:

1. Use a larger dataset to improve training stability, generalization, and evaluation strength. [24]
2. Explore more advanced AI architectures for MRI-to-PET synthesis and image enhancement. Recent literature includes attention-based CNNs [1], diffusion-based PET synthesis [13], joint diffusion attention models [14], and adversarial MRI-to-PET approaches [16].
3. Extend pattern recognition work beyond healthy brain scans toward medically meaningful abnormalities, such as tumor-related features, only under appropriate clinical and ethical supervision.
4. Strengthen validation through multi-expert review, external datasets, and clinically grounded evaluation protocols.

## Responsible use

This repository should be used for education, research prototyping, and reproducibility review. It should not be deployed in clinical settings without rigorous validation, medical oversight, regulatory review, and dataset governance.
