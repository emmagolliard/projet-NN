# Deep Learning Project – Notebooks

This folder contains the main Jupyter notebook for our Formula 1 Team Classification project at ESILV.

## Main Notebook

`projet_nn.ipynb`

The notebook contains the complete workflow, from dataset preparation to model training, additional experiments and final evaluation.

## Notebook Organization

### 1. Project Introduction

Presentation of the classification task, the 10 Formula 1 teams and the different approaches evaluated.

### 2. Environment and Configuration

Configuration of the libraries, image size, batch size, random seed and training parameters.

Images are resized to 160 × 160 pixels.

### 3. Dataset Download

Download of the F1 Car Recognition dataset, version 11, from Roboflow.

### 4. YOLO Annotation Conversion

Conversion of YOLO bounding boxes into cropped images of individual Formula 1 cars.

### 5. Image Grouping and Duplicate Analysis

Grouping of related photographs using source filenames and perceptual hashing.

The notebook constructs 2,085 groups and checks for potential duplicates between datasets.

Four ambiguous image pairs remain identified for possible visual review.

### 6. Dataset Splitting

Creation of new training, validation and test sets based on the image groups.

The resulting datasets contain:

- Training: 8,031 images
- Validation: 1,539 images
- Test: 1,776 images

### 7. Data Loading

Loading and resizing images using TensorFlow datasets.

The models use preprocessing adapted to their architectures:

- Custom CNN: pixel values scaled to [0, 1].
- MobileNetV2: pixel values scaled to [-1, 1].

### 8. Custom CNN Architectures

Implementation of two different CNN architectures:

- A CNN with two convolutional blocks and 24,202 trainable parameters.
- A CNN with three convolutional blocks and 102,154 trainable parameters.

The models are compared to investigate the influence of network depth.

### 9. CNN Training and Evaluation

Training the CNN architectures using Adam and sparse categorical cross-entropy, with EarlyStopping.

Training and validation curves are used to analyze learning behavior.

### 10. Data Augmentation

Training a three-block CNN with image transformations to investigate their influence on generalization.

The augmented model achieved 78.83% test accuracy, compared with 80.91% for the original three-block CNN.

### 11. MobileNetV2 Transfer Learning

Using MobileNetV2 pretrained on ImageNet with a frozen backbone and a new classification head.

This model achieved 80.80% test accuracy.

### 12. MobileNetV2 Fine-Tuning

Fine-tuning selected pretrained layers with a reduced learning rate and frozen BatchNormalization layers.

This improved the test accuracy to 84.74%.

### 13. Validation Comparison

Comparing the five trained models on the same validation dataset using accuracy, loss and macro F1-score.

### 14. Final Test Evaluation

Evaluating all models on the same 1,776 test images.

| Model | Accuracy |
|---|---:|
| MobileNetV2 fine-tuned | **84.74%** |
| CNN – 3 blocks | 80.91% |
| MobileNetV2 frozen | 80.80% |
| CNN – 3 blocks with augmentation | 78.83% |
| CNN – 2 blocks | 62.27% |

The notebook also includes classification reports and confusion matrices.

### 15. Grayscale Experiment

Evaluating the fine-tuned MobileNetV2 on grayscale test images.

Accuracy decreased from 84.74% to 32.77%, indicating sensitivity to the removal of color information.

### 16. Error Analysis

Examining misclassified images to better understand the remaining difficulties in Formula 1 team recognition.

### 17. Reproducibility and Results

Saving experimental reports and trained models.

The notebook includes code to create an archive of the reports on Google Drive. Trained model files must be backed up separately if they need to be retained after the Colab session ends.

### 18. Project Conclusions and Limitations

Discussion of the main experimental results, improvements over the initial project version and remaining methodological limitations.

### 19. Oral Examination Preparation

Technical questions and explanations covering CNNs, transfer learning, fine-tuning, data augmentation, model evaluation and data leakage.

## Running the Notebook

The notebook is designed for Google Colab.

To reproduce the experiments:

1. Open `projet_nn.ipynb` in Colab.
2. Select a GPU runtime if available.
3. Run the installation and configuration cells.
4. Download the Roboflow dataset using a personal API key.
5. Run dataset conversion, grouping and splitting.
6. Check the similarity analysis results.
7. Train and evaluate the models.
8. Review the plots, evaluation tables and final conclusions.

The dataset and trained model files are not included directly in the GitHub repository.

## Important Notes

The main project results come from the improved grouped dataset split, not the original Roboflow split.

The grouping and hashing methods reduce the likelihood of data leakage but do not prove that every image is independent.

The notebook contains the code, saved outputs, figures and interpretations from the executed experiments.
