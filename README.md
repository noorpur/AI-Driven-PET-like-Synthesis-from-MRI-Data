# AI-Driven PET-like Synthesis from MRI Data

Senior-year undergraduate final year project in Electrical Engineering at CEME, National University of Sciences and Technology (NUST), 2024.

This repository contains an experimental deep-learning pipeline for synthesizing PET-like brain images from MRI inputs. The project explores whether more accessible MRI modalities, especially T1-weighted and FLAIR scans, can be used to generate PET-like outputs with image-to-image translation and super-resolution models.

> **Important:** This is an academic research prototype. It is not a medical device, not clinically validated for diagnosis, and must not be used for patient-care decisions.

## Project summary

The project combines two software models:

1. **Pix2Pix conditional GAN**  
   Takes concatenated T1 MRI and FLAIR MRI slices as input and synthesizes PET-like images. Pix2Pix-style MRI-to-PET synthesis is discussed in related work [3].

2. **Fast Medical Image Super Resolution (FMISR)**  
   Enhances the synthesized PET-like output using a modified SRCNN-style architecture inspired by fast medical image super-resolution work [23].

The broader final-year project also investigated local hardware implementation concepts using FPGA, DSP Kit, and Raspberry Pi workflows for medical-image processing and deployment-oriented experimentation.

## Motivation

PET imaging can provide valuable functional information, but PET scanners are expensive, less widely available, and require radioactive tracers. MRI is more accessible and non-invasive. This project investigates an AI-assisted alternative that attempts to synthesize PET-like information from MRI data as an exploratory healthcare-accessibility tool [1], [2], [3], [4].

## Dataset

The project was developed around the **CERMEP-IDB-MRXFDG** dataset, which contains multimodal brain imaging data from 37 normal adult subjects, including FDG-PET, T1 MRI, FLAIR MRI, and CT scans [24].

The dataset is **not included** in this repository. Medical imaging datasets can have access restrictions, storage size issues, and citation/licensing requirements. Place your local dataset in a separate data directory and update notebook paths before running.

## Repository structure

```text
.
├── notebooks/
│   ├── pix2pix_slice_final.ipynb        # Pix2Pix MRI-to-PET-like synthesis workflow
│   └── FMISR_with_pix2pix.ipynb         # FMISR enhancement workflow after Pix2Pix output
├── src/
│   ├── pix2pix_slice_final.py           # Python export of the Pix2Pix notebook
│   └── FMISR_with_pix2pix.py            # Python export of the FMISR notebook
├── docs/
│   ├── README.md                        # Documentation/chapter index
│   ├── REFERENCES.md                    # Full bibliography adapted from report
│   ├── chapters/                        # Report-style README chapters
│   ├── data.md                          # Dataset and expected folder layout notes
│   ├── methodology.md                   # Model pipeline summary
│   ├── results.md                       # Reported evaluation metrics
│   └── github_upload.md                 # Terminal upload instructions
├── CITATION_NOTES.md
├── requirements.txt
├── .gitignore
├── .gitattributes
└── LICENSE
```

## Documentation chapters

The report has been converted into GitHub-friendly chapter notes:

- [Problem Motivation](docs/chapters/01-problem-motivation.md)
- [Imaging Background and Literature](docs/chapters/02-imaging-background-and-literature.md)
- [Dataset and Preprocessing](docs/chapters/03-dataset-and-preprocessing.md)
- [Model Pipeline](docs/chapters/04-model-pipeline.md)
- [Pix2Pix Model](docs/chapters/05-pix2pix-model.md)
- [FMISR Enhancement Model](docs/chapters/06-fmisr-enhancement.md)
- [Hardware and Local Deployment](docs/chapters/07-hardware-and-local-deployment.md)
- [Results and Metrics](docs/chapters/08-results-and-metrics.md)
- [Clinical Expert Evaluation](docs/chapters/09-clinical-expert-evaluation.md)
- [Limitations and Future Work](docs/chapters/10-limitations-and-future-work.md)
- [References](docs/REFERENCES.md)

## Installation

Create and activate a Python environment:

```bash
python -m venv .venv
source .venv/bin/activate      # macOS/Linux
# .venv\Scriptsctivate       # Windows PowerShell
```

Install dependencies:

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

For GPU training, install a TensorFlow build compatible with your CUDA/cuDNN setup. Google Colab is also supported, but notebook paths will need to be adjusted for your Google Drive layout.

## How to run

1. Download or prepare the MRI/PET dataset locally.
2. Update the dataset paths inside the notebooks. The original notebooks used Google Colab paths such as `/content/drive/MyDrive/...`.
3. Run the Pix2Pix notebook first:

```bash
jupyter notebook notebooks/pix2pix_slice_final.ipynb
```

4. Run the FMISR notebook after Pix2Pix outputs are available:

```bash
jupyter notebook notebooks/FMISR_with_pix2pix.ipynb
```

The notebooks currently represent the original research workflow. They are preserved for transparency and reproducibility, but you should review paths, dataset organization, and model-save locations before running.

## Reported results

From the final project evaluation:

| Model stage | Metric | Reported value |
|---|---:|---:|
| Pix2Pix PET-like synthesis | SSIM | 0.98 |
| FMISR-enhanced PET-like output | PSNR | 22.24 dB |

A medical oncologist also reviewed the final AI-model outputs and described them as visible, clear, and good quality, with predicted images reflecting anatomical and functional features from the corresponding scans. This is included as qualitative expert feedback, not clinical approval.

## Author

**Noor Ul Ain Zahra**  
Electrical Engineering, CEME NUST  
Final Year Project, 2024

## Citation

Please see [`docs/REFERENCES.md`](docs/REFERENCES.md) and [`CITATION_NOTES.md`](CITATION_NOTES.md). The dataset source should be cited as CERMEP-IDB-MRXFDG [24].

## License

This project is released under the MIT License. Update the license before publishing if your university, dataset provider, or supervisor requires a different licensing arrangement.

## Output Previews

The Jupyter notebooks are included for reproducibility, but running them requires access to the CERMEP-IDB-MRXFDG dataset. The raw medical imaging dataset is not included in this repository because access should be requested from the dataset authors.

For anyone who wants to view the model outputs without setting up the dataset, I have included PDF previews of the executed notebooks:

- [`notebooks/pix2pix-results-preview.pdf`](notebooks/pix2pix-results-preview.pdf)  
  Shows Pix2Pix MRI-to-PET-like synthesis outputs.

- [`notebooks/fmisr-results-preview.pdf`](notebooks/fmisr-results-preview.pdf)  
  Shows FMISR enhancement outputs after Pix2Pix synthesis.
