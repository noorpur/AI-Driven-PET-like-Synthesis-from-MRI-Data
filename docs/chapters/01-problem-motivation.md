# Chapter 1: Problem Motivation

PET imaging is clinically useful because it captures functional and metabolic information, but it is expensive, logistically demanding, and relies on radioactive tracers. MRI, by contrast, is more widely available and does not require radiotracer administration. The project was motivated by this gap: can MRI data be used to synthesize PET-like images as an exploratory, accessibility-focused imaging aid? [1], [2], [3], [4]

This project was developed during my senior year as an Electrical Engineering student at CEME NUST in 2024. The technical goal was to build a deep-learning pipeline that takes MRI inputs and produces PET-like output images. The broader motivation was healthcare access, especially in regions where PET scanner availability is limited. [2]

## Research objective

The objective was to synthesize PET-like brain images from MRI scans using artificial intelligence models. The final pipeline uses T1-weighted MRI and FLAIR MRI as input modalities, then generates PET-like outputs using image-to-image translation and enhancement stages. [3], [10], [11]

## Important disclaimer

This repository is an academic research prototype. It is not a medical device, is not cleared for clinical use, and must not be used to make patient-care decisions. The generated images should be treated as experimental outputs.
