# Chapter 3: Dataset and Preprocessing

## Dataset

The project used the CERMEP-IDB-MRXFDG dataset, which contains FDG-PET, T1 MRI, FLAIR MRI, and CT images from 37 normal adult human subjects. The dataset was selected because it provides paired MRI and PET modalities suitable for image-to-image translation experiments. [24]

The dataset itself is not included in this repository. Medical imaging datasets can be large and may have separate access, licensing, and citation requirements. Users should obtain the dataset from its official source and cite it appropriately. [24]

## Modalities used

The model uses:

- T1-weighted MRI
- FLAIR MRI
- PET images as ground-truth targets

The T1 and FLAIR images are concatenated as the MRI input representation. PET images are used as the target modality during supervised training.

## Preprocessing workflow

The report describes the original scans as NIfTI-format medical images. These were converted into tensor representations so they could be used in TensorFlow/Keras model pipelines. The workflow extracted central 2D slices, normalized pixel intensities, and expanded dimensions where needed so the data could be batched and passed into the neural networks. [21], [24]

## Train/test split

The project used 37 subjects in total. The report describes a 70/30 split, with 26 subjects used for training and 11 subjects used for testing.

## Reproducibility note

Because the notebooks were originally developed in Google Colab, paths may point to Google Drive locations. Before running locally, update dataset paths and confirm the folder structure expected by the notebooks.
