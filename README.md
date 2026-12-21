# SmartSign Global

https://epsilonaiglobal.com/eg/en/

Educational deep learning project for classification of **44 common international traffic sign types**.

- **[Live GitHub Pages demo](https://davidhany306.github.io/SmartSign-Global/)** — upload and crop an image; the CNN runs entirely in your browser.
- [Simplified notebook](Traffic_Sign_Recognition_Global_Simple.ipynb) — data preparation, five EDA visualizations, Basic CNN, Improved CNN, MobileNetV2, two optimization experiments, validation selection, test metrics, confusion matrix, model export.
- [Dataset source](https://www.kaggle.com/datasets/nomihsa965/traffic-signs-dataset-mapillary-and-dfg) — Mapillary + DFG cropped road signs; dataset files are downloaded separately.

## Demonstration model

| Metric | Result |
| --- | ---: |
| Classes | 44 |
| Training images | 12,306 |
| Validation images | 2,719 |
| Held-out test images | 2,761 |
| Training epochs | 8 |
| Held-out test accuracy | 93.37% |
| Macro F1 | 92.34% |

These measurements refer to the included previously trained **Basic CNN** and corresponding browser weights, not the full model comparison in the simplified notebook. Country-level generalization has not been measured.

## Run the trained Streamlit app

```bash
git clone https://github.com/davidhany306/SmartSign-Global.git
cd SmartSign-Global
pip install -r requirements.txt
streamlit run app.py
```

The trained `best_model.keras` and matching `class_names.json` are included. You can use this app without retraining.

## Train the notebook

1. Install `requirements.txt` in Python 3.11/3.12 (or use Google Colab with a GPU).
2. Start Jupyter from the repository directory and open the simplified notebook.
3. Run all cells. The included `download_dataset.py` retrieves only the 44 crop folders from the source archive (21,849 images; roughly 135 MB compressed), rather than the entire 12.5 GB archive. Alternatively, set `SMARTSIGN_DATASET_DIR` to your extracted crops folder.
4. Default training is 10 epochs per model/configuration. Set `SMARTSIGN_EPOCHS=1` for an end-to-end quick check. 
5. The notebook exports a newly selected model and class names, along with validation and test results. Keep the included browser demo weights or export new browser weights separately; retraining the notebook does not automatically update the static site.

For Colab, clone the repository, change to its directory, and open the notebook. If the helper is not available, the notebook falls back to KaggleHub.

## Files

- `index.html`: standalone browser-local inference demo for GitHub Pages.
- `best_model.keras`, `class_names.json`: trained 44-class Keras classifier and label mapping.
- `demo_metrics.json`: results for the included demonstration model.
- `app.py`: Streamlit interface with manual cropping.
- `download_dataset.py`, `selected_classes.json`: source download and selected categories.
- `Traffic_Sign_Recognition_Global_Simple.ipynb`: lecture-style notebook.

## Data attribution and limitations

The project is based on the Mapillary + DFG crop dataset hosted on Kaggle, and the original [Mapillary Traffic Sign Dataset](https://www.mapillary.com/dataset/trafficsign) ([research paper](https://arxiv.org/abs/1909.04422)). Use the data under its applicable terms for educational research; raw dataset photographs are not included or redistributed here. The examples on the public page are original illustrations, not test photographs. The model identifies cropped signs, does not read the exact speed-limit value or identify the country, and may confidently predict incorrectly on unfamiliar images. Do not use for driving or safety decisions.
