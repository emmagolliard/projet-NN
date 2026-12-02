# Formula 1 Team Classification – Deep Learning Project

## Project Overview

This project was developed as part of the Deep Learning module at ESILV by Golliard, Gérard and Flandin.

Our objective is to classify Formula 1 racing cars into 10 teams using deep learning. We developed and compared custom Convolutional Neural Networks (CNNs) and a pretrained MobileNetV2 model.

We also investigated how CNN architecture, data augmentation, fine-tuning and color information affect classification performance.

An important part of the project was improving the reliability of our dataset by identifying and grouping related images before splitting the data.

## Dataset

We used version 11 of the [F1 Car Recognition dataset on Roboflow](https://universe.roboflow.com/yoav-fogel-yia3f/f1-car-recognition).

The original dataset contains images annotated for object detection in YOLO format. We converted the bounding boxes into individual cropped car images to create a classification dataset.

The 10 classes are:

- Alfa Romeo
- AlphaTauri
- Alpine
- Aston Martin
- Ferrari
- Haas
- McLaren
- Mercedes
- Red Bull Racing
- Williams

### Dataset Preparation

During our first experiments, we identified visually similar images appearing across the original training, validation and test sets.

To reduce the risk of data leakage, we improved our preprocessing pipeline by grouping images based on their source filenames and perceptual similarity before creating new splits.

The final dataset contains:

| Dataset | Images |
|---|---:|
| Training | 8,031 |
| Validation | 1,539 |
| Test | 1,776 |
| Total | 11,346 |

The images were organized into 2,085 groups, which were assigned to the training, validation or test set.

We also performed duplicate checks using SHA-256 and perceptual hashing (pHash). No exact duplicates or cross-split image pairs with a pHash distance of 3 or less were detected.

However, four ambiguous image pairs were identified for visual inspection. Therefore, the procedure reduces the risk of data leakage without guaranteeing complete independence between all images.

## Models

We trained and evaluated five models.

### 1. Custom CNN – Two Convolutional Blocks

We first developed a relatively simple CNN using two convolutional blocks.

This model was used to investigate whether a smaller network could learn enough visual features to distinguish the Formula 1 teams.

It contains 24,202 trainable parameters.

### 2. Custom CNN – Three Convolutional Blocks

We then developed a deeper CNN with three convolutional blocks using 32, 64 and 128 filters.

The architecture also uses GlobalAveragePooling2D, a Dense layer, Dropout and a Softmax output layer.

It contains 102,154 trainable parameters.

This model performed significantly better than the two-block version.

### 3. Custom CNN with Data Augmentation

We trained the three-block CNN with additional image transformations, including small rotations, zooms and contrast variations.

The objective was to determine whether increasing the diversity of the training images could improve generalization.

In our experiments, the augmented model performed slightly worse than the original three-block CNN.

### 4. MobileNetV2 – Transfer Learning

We used MobileNetV2 pretrained on ImageNet.

We removed its original classification head and added a new head adapted to the 10 Formula 1 teams.

During the initial training phase, the pretrained backbone was frozen, and only the new classification layers were trained.

### 5. MobileNetV2 – Fine-Tuning

We then fine-tuned part of the MobileNetV2 backbone using a smaller learning rate.

The last 30 layers were considered for fine-tuning, while BatchNormalization layers remained frozen.

This allowed the model to adapt some of its pretrained visual features to our classification task.

Fine-tuned MobileNetV2 achieved the best overall results.

## Results

All five models were evaluated on the same new test set of 1,776 images.

| Model | Test Accuracy | Macro F1 | Test Loss |
|---|---:|---:|---:|
| MobileNetV2 fine-tuned | **84.74%** | **0.839** | **0.5127** |
| CNN – 3 blocks | 80.91% | 0.799 | 0.6317 |
| MobileNetV2 frozen | 80.80% | 0.799 | 0.6334 |
| CNN – 3 blocks with augmentation | 78.83% | 0.780 | 0.6587 |
| CNN – 2 blocks | 62.27% | 0.580 | 1.0763 |

The three-block CNN significantly outperformed the two-block version.

Fine-tuning improved MobileNetV2 accuracy from 80.80% to 84.74%, an increase of 3.94 percentage points.

The data augmentation settings tested did not improve the CNN's performance, illustrating that image transformations must be adapted to the dataset.

## Additional Experiment – Impact of Color

We investigated the influence of color information by evaluating the fine-tuned MobileNetV2 on grayscale versions of the test images.

The model was not retrained for this experiment.

| Image Type | Accuracy | Macro F1 |
|---|---:|---:|
| Original RGB images | 84.74% | 0.839 |
| Grayscale images | 32.77% | 0.290 |

Accuracy decreased by 51.97 percentage points.

This result suggests that the model is sensitive to color information, which is consistent with the importance of Formula 1 liveries.

However, grayscale conversion also changes the input distribution, so this experiment does not prove that the model relies exclusively on color.

## Evaluation and Analysis

We evaluated the models using:

- Accuracy and loss
- Precision, recall and F1-score
- Macro F1-score
- Confusion matrices
- Training and validation curves
- Visual inspection of classification errors

These analyses helped us understand the differences between models and identify teams that remained difficult to classify.

## Technologies Used

- Python
- TensorFlow and Keras
- Google Colab
- Roboflow
- NumPy and Pandas
- Scikit-learn
- Matplotlib
- Pillow
- ImageHash

## Repository Structure

```text
Projet-NN-/
├── README.md
└── notebooks/
    ├── README.md
    └── projet_nn.ipynb
```

## How to Run

1. Open `notebooks/projet_nn.ipynb` in Google Colab.
2. Enable GPU acceleration if available.
3. Install the required Python libraries.
4. Download the dataset using Roboflow.
5. Execute the dataset preparation and image grouping cells.
6. Review any ambiguous image pairs identified by the similarity analysis.
7. Run the model training and evaluation cells.
8. Compare the results and analyze the confusion matrices.

A personal Roboflow API key is required to download the dataset. The key must not be committed to GitHub.

The notebook can be executed in Google Colab, although model training requires significant computational resources.

## Limitations

Our approach still has several limitations.

Although the improved dataset preparation reduces the risk of data leakage, perceptual hashing cannot guarantee that all related photographs have been identified.

The classes are not perfectly balanced, and some teams share similar visual characteristics.

The grayscale experiment also introduces a distribution shift because the model was trained using RGB images.

Finally, the results depend on the dataset, model configurations and training conditions. They should not be interpreted as universal performance guarantees.

## Conclusion

This project allowed us to compare different deep learning approaches for Formula 1 team classification.

We found that increasing CNN depth improved performance in our experiments, while the tested data augmentation settings did not provide an improvement.

Transfer learning offered strong results, and fine-tuning MobileNetV2 achieved the highest test accuracy at 84.74%.

Beyond model performance, the project highlighted the importance of reliable dataset splitting, controlled experiments and careful interpretation of evaluation metrics.
