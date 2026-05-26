# Dataset Notes

The project used the CERMEP-IDB-MRXFDG dataset, which contains FDG-PET, T1 MRI, FLAIR MRI, and CT images from 37 normal adult human subjects [24]. The dataset is not redistributed in this repository.

## Expected modalities

- T1-weighted MRI
- FLAIR MRI
- PET target image

The original workflow converted NIfTI medical image files into tensor representations, extracted central 2D slices, normalized values, and prepared batched TensorFlow/Keras pipelines.

## Local folder suggestion

```text
data/
├── T1/
├── FLAIR/
└── PET/
```

Update notebook paths before running. The original notebooks were written for Google Colab/Google Drive paths.

See [`docs/chapters/03-dataset-and-preprocessing.md`](chapters/03-dataset-and-preprocessing.md) and [`docs/REFERENCES.md`](REFERENCES.md) for details and citations.
