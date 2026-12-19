# Notebook verification

On December 19, 2026, all 27 code cells of the repository notebook were executed sequentially in an IPython session with TensorFlow CPU 2.19.1. The Jupyter kernel could not start in the restricted test environment because of its local socket permissions, so the actual notebook cells were executed in-process using IPython (including the pip magic).

- Real source data: 21,849 downloaded cropped images, all 44 classes.
- Split: 15,295 train, 3,254 validation, 3,300 held-out test images.
- All five EDA charts generated.
- Basic CNN, Improved CNN and ImageNet-pretrained MobileNetV2 trained.
- Lower-learning-rate and larger-batch-size experiments trained.
- Validation comparison, training curves, classification report, confusion matrix, error gallery and held-out test metrics completed.
- A new model and its class index were exported and a sample prediction executed.
- Browser inference also matched the included original trained Keras model's 12 held-out fixtures (tested locally, not published as images).

**Verification settings:** one epoch per run on the full source dataset (`SMARTSIGN_EPOCHS=1`), to check every code cell. The default notebook uses 10 epochs. The files `smoke_validation_results.csv` and `smoke_test_results.csv` are from the one-epoch verification run and are NOT the reported performance of the pre-trained demo. The included `best_model.keras` and browser demo are the earlier eight-epoch Basic CNN (93.37% held-out test accuracy).
