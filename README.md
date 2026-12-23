# SegVision AI — U-Net Lab 4
Binary segmentation demonstration with separately trained pedestrian and liver U-Nets. 128×128 RGB input, no clinical use.
## Deploy
Upload the extracted files directly into the repository root. This flat layout expects pedestrian.tflite, liver.tflite, the matching history/predictions/metrics files, requirements.txt, and the uniquely named pedestrian_test_*.png and liver_test_*.png image/mask pairs alongside app.py. Streamlit Community Cloud: branch main, app.py, Python 3.11. No secrets. The TFLite models are exported from the best validation-loss checkpoints, using float16 weights; measured test results accompany each.
## Run locally
Python 3.11; pip install -r requirements.txt; streamlit run app.py.
## Dataset attribution
- Penn-Fudan Pedestrian Database: https://www.cis.upenn.edu/~jshi/ped_html/
- Xu Yiming et al. (2022), Annotated Ultrasound Liver images, Zenodo, https://doi.org/10.5281/zenodo.7272660 (CC BY 4.0, attribution required; the original listing also requests contacting authors). Kaggle distribution: https://www.kaggle.com/datasets/orvile/annotated-ultrasound-liver-images-dataset. Public dataset examples resized, masks rasterized and merged where applicable. Verify redistribution permission and remove identifying information before public deployment.
- Ronneberger, Fischer, Brox (2015), U-Net, https://doi.org/10.1007/978-3-319-24574-4_28.
## Limitations
Small datasets and resized inputs reduce generalization and boundary detail; patient-level separation could not be verified. No diagnosis or safety decision should rely on this demo.
