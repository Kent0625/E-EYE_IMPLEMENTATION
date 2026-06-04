# Dataset Notes

This folder documents datasets for the E-Eye model. Raw datasets are intentionally ignored by Git through `.gitignore`.

## Current Local Status

`LPW.zip` is already present in the project root.

- Size: 2,576,433,029 bytes
- SHA256: `D5CA8A0D142088ACB876A2946B181CD5EAD158C3449121825565CCBFF4924409`
- Contents checked: LPW participant folders with `.avi` videos and `.txt` labels

Do not commit `LPW.zip` to GitHub. Keep it local, extract it into `data/raw/`, or place it in external research storage.

## Dataset Use Plan

| Dataset | Access status | Intended use | Refractive-error labels |
| --- | --- | --- | --- |
| LPW | Public via DaRUS DOI `10.18419/DARUS-3237`; CC BY-NC-SA 4.0 | Pupil detection, pupil ellipse/center learning, frame-quality robustness | No |
| OpenEDS | Request-based access through the original OpenEDS/Meta Research challenge page | Eye-region segmentation for pupil, iris, sclera, and background | No |
| OpenEDS2020 | Request-based access; dataset paper lists `openeds2020@fb.com` | Temporal eye-image learning, gaze/segmentation auxiliary pretraining | No |
| CASIA-IrisV4 | Research/educational use with redistribution restrictions | Near-infrared iris/eye texture feature learning | No |
| TEyeD | Public large-scale dataset, but very large | Optional subset for eye-state, pupil/iris/eyelid robustness | No |
| E-Eye local dataset | Locally collected by the project team | Final supervised fine-tuning and final evaluation | Yes |

## GitHub Guidance

GitHub repositories should contain code and documentation, not the raw datasets. For reproducibility, commit:

- download scripts
- dataset source links
- preprocessing scripts
- train/validation/test split definitions without private subject identifiers
- model configuration files

For raw data storage, use an external storage location such as an institutional drive, Google Drive/OneDrive, OSF, Zenodo, or DVC remote storage, depending on your school and ethics requirements.
