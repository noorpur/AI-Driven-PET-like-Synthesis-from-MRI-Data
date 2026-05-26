# Chapter 7: Hardware and Local Deployment

The project also explored hardware-oriented medical image processing as a proof of concept. These components were included to think beyond notebooks and toward local processing environments.

## FPGA pattern detection

An FPGA implementation was explored for pattern detection in brain scan images. The flow used convolution with a Laplacian filter, a second convolution stage for pattern comparison, max pooling, thresholding, and counting. This was intended as a hardware-level demonstration of image pattern recognition.

## DSP Kit implementation

A DSP Kit workflow implemented a similar pattern-search concept in a higher-level hardware programming environment. The report describes the DSP implementation as retaining images in two-dimensional vector form while following the same broad logic as the FPGA approach.

## Raspberry Pi deployment

A Raspberry Pi 3 B+ was used to host and run the MRI-to-PET synthesis model in a localized environment. This supported the idea of keeping more medical image processing local rather than relying entirely on cloud execution.

## Deployment caveat

These hardware workflows are proof-of-concept components. They are not production medical systems and do not establish clinical readiness.
