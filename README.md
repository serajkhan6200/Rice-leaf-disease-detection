# Rice Leaf Disease Detection

A Streamlit dashboard that classifies rice leaf images using a MobileNetV2 model trained with transfer learning. The app supports three disease classes: Bacterial leaf blight, Brown spot, and Leaf smut.

## Dashboard

- **Leaf analysis** — Upload a JPG or PNG, or choose a bundled example. View the predicted class and model scores for all three diseases.
- **Dataset overview** — Explore class counts, sample images, image quality checks, and the training, validation, and test split.
- **Model evaluation** — Review test accuracy, the confusion matrix, and per-class metrics. Download the evaluation table as a CSV.

## Dataset and results

The project uses the PRCP-1001 RiceLeaf dataset. The supplied archive contains 119 readable images, split into 71 training, 24 validation, and 24 test images.

| Disease | Dataset images | Correct test predictions | Test recall |
| --- | ---: | ---: | ---: |
| Bacterial leaf blight | 40 | 8 of 8 | 100% |
| Brown spot | 40 | 8 of 8 | 100% |
| Leaf smut | 39 | 5 of 8 | 62.5% |
| **Total** | **119** | **21 of 24** | |

**Test accuracy was 87.5%, and macro F1-score was 0.866.** Validation accuracy was 95.83% at the epoch selected by validation loss. All three test errors involved Leaf smut.

## Model

The model uses a frozen, ImageNet-pretrained MobileNetV2 feature extractor and a three-class output layer. Images are converted to RGB and padded to 224 × 224 pixels while preserving their aspect ratio. Augmentation is applied during training.

## Run locally

Use Python 3.12. From the root of the cloned repository, run:

```bash
cd Rice_Leaf_Website/Rice_Leaf_Website_Updated
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Open the local URL shown in the terminal. The dashboard loads the bundled `rice_leaf_cnn.keras` model and `class_names.json` for inference.

## Limitations

Results come from a single split with 24 test images. Performance on new farms and different capture conditions has not been established. The model predicts one of the three supported disease classes, so healthy leaves and other diseases are outside its evaluated scope.
