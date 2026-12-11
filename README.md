# ELSiP

Implementation accompanying *Adaptive Cross-Scale Fusion of Foundation Models for Eyelid Malignancy Diagnosis*. ELSiP integrates slide-level context, patch-level morphology and clinical metadata. The study evaluates 1,975 whole-slide images from 1,471 patients at four centers, including three independent external cohorts. The reader study does not establish equivalence or superiority to the senior pathologist.

## Installation

### Setup

1. Clone the repository:
   ```bash
   git clone https://github.com/Zzihao123/ELSiP
   cd ELSiP
   ```

2. Create and activate the conda environment, and install dependencies:
   ```bash
   conda env create -f environment.yml
   conda activate ELSiP
   ```

<!-- ### Install Time
- Fresh installation with conda environment creation: ~10-15 minutes on a normal desktop computer
- Installation of additional dependencies: ~5 minutes
- Download of pretrained models (optional): ~10-20 minutes depending on internet speed -->

## Instructions for Use

### Data Preparation

The repository does not distribute study slides, clinical records or per-slide feature files. Use a locally authorized dataset. The numerical Source Data workbooks for Figs. 2–4 are associated with the paper and are not the training inputs.

1. Prepare a local CSV with `case_id`, `slide_id` and `label` columns; the multimodal dataset also reads `sex`, `age` and `other_translated` when supplied. Keep the CSV outside version control.
2. Extract patch and slide features (e.g. using [TRIDENT](https://github.com/mahmoodlab/TRIDENT)). The TITAN/CONCH v1.5 scripts expect `slide_features_titan/` and `features_conch_v15/` under the feature root.
3. Set the local input paths before invoking the scripts. The patch reference HDF5 supplies the pipeline's shared level-0 patch size in the `coords` dataset attribute `patch_size_level0`.

```bash
export ELSIP_METADATA_CSV=/path/to/local/metadata.csv
export ELSIP_DATA_ROOT=/path/to/local/features
export ELSIP_PATCH_REFERENCE_H5=/path/to/local/reference.h5
```

### Running on Your Data

#### Generate Data Splits

Create splits for your dataset:
```bash
cd src
bash sh_tools/1_create_splits.sh
```

#### Train the ELSiP Model

Train and evaluate the model:
```bash
bash sh_tools/2_train_multimodal.sh
```

#### Evaluate the ELSiP Model

Evaluate the performance of the trained model:
```bash
bash sh_tools/3_eval_multimodal.sh
```
Refer to our paper for detailed results.

## License

This project is licensed under the [Apache-2.0 license](LICENSE).

## Acknowledgments

This project was built on the top of amazing works, including [CLAM](https://github.com/mahmoodlab/CLAM), [CONCH](https://github.com/mahmoodlab/CONCH), [QuiltNet](https://huggingface.co/wisdomik/QuiltNet-B-32), [PathGen-CLIP](https://huggingface.co/jamessyx/PathGen-CLIP), and [PreservedSiteCV](https://github.com/fmhoward/PreservedSiteCV). We thank the authors for their great works.