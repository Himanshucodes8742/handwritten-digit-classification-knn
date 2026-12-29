# Handwritten Digit Classification Using KNN and Logistic Regression

## Project Overview

This project was developed as part of Week 1 of the SkillMe Machine Learning Virtual Internship under the VisionAI: Local Computer Vision & Multi-Modal Intelligence Studio program.

The objective is to classify handwritten digits from 0 to 9 using K-Nearest Neighbors (KNN) and compare its performance with Logistic Regression.

## Dataset

The project uses Scikit-learn's built-in Digits dataset.

- Total samples: 1,797
- Image dimensions: 8 × 8 pixels
- Number of features: 64
- Number of classes: 10 (0–9)
- Training samples: 1,437
- Testing samples: 360
- Train-test split: 80:20
- Random state: 42

## Technologies Used

- Python
- NumPy
- Pandas
- Matplotlib
- Scikit-learn
- Google Colab
- GitHub

## Project Methodology

1. Load and explore the handwritten digits dataset.
2. Visualize the first 10 digit images.
3. Split the dataset into training and testing sets.
4. Train the K-Nearest Neighbors classifier.
5. Compare different values of n_neighbors.
6. Identify the best performing K value.
7. Visualize predicted and actual digit labels.
8. Analyze misclassified images using a confusion matrix.
9. Train a Logistic Regression model on the same dataset split.
10. Compare the performance of both algorithms.

## KNN Performance

Four different values of K were evaluated to study the effect of hyperparameter selection.

| Number of Neighbors (K) | Test Accuracy |
|---|---|
| 1 | [97.777778] |
| 3 | [98.333333] |
| 5 | [98.611111] |
| 9 | [98.055556] |

## Model Comparison

| Machine Learning Algorithm | Test Accuracy |
|---|---|
| Best KNN Classifier | [98.61%] |
| Logistic Regression | [97.50%] |

## Key Learnings

- Understanding image representation as numerical features.
- Implementing supervised machine learning algorithms.
- Understanding the importance of train-test splitting.
- Analyzing the effect of hyperparameter selection.
- Comparing distance-based and linear classification algorithms.
- Evaluating model performance and analyzing misclassifications.

## How to Run

1. Open the Jupyter Notebook in Google Colab.
2. Install the required dependencies if necessary.
3. Run all cells sequentially.
4. Explore the visualizations and model comparison results.

## Future Improvements

- Use GridSearchCV for hyperparameter optimization.
- Apply cross-validation for reliable model selection.
- Compare additional algorithms such as SVM and Random Forest.
- Extend the project to the MNIST dataset.

## Conclusion

This project demonstrates the application of machine learning algorithms to handwritten digit classification. It explores the impact of hyperparameter selection and compares KNN with Logistic Regression using the same training and testing datasets.

Developed as part of the SkillMe Machine Learning Virtual Internship — Week 1.


## Week 2 — Compare Models and Learn from Mistakes

### Objective

Compare multiple machine learning classifiers using 5-fold cross-validation, investigate the effect of feature scaling and hyperparameter tuning, analyze classification errors, and extend handwritten digit recognition to the MNIST dataset.

### Models Implemented

- Logistic Regression
- K-Nearest Neighbors
- Support Vector Machine
- Random Forest

### Cross-Validation Results

| Model | Mean CV Accuracy |
|---|---|
| Logistic Regression | [0.953363] |
| KNN | [0.983292] |
| SVM | [0.986082] |
| Random Forest | [0.973555] |

### Feature Scaling and Hyperparameter Tuning

StandardScaler was evaluated using a Scikit-learn Pipeline to prevent data leakage during cross-validation. GridSearchCV was used to investigate different hyperparameter configurations.

- Best classifier: [SVM]
- Accuracy before scaling: [98.61%]
- Accuracy after scaling: [97.77%]
- Final cross-validation accuracy: [99.17%]
- Final Digits test accuracy: [98.61%]

### Error Analysis

A confusion matrix and a gallery of misclassified images were used to investigate model performance.

- Most frequently confused digits: [7 and 9]
- Number of incorrect predictions: [5]

### MNIST Classification

The selected classifier was trained on a randomly selected, stratified subset of the MNIST training dataset.

- Image dimensions: 28 × 28 pixels
- Features: 784
- Training samples: 10,000
- Testing samples: 10,000
- Pixel normalization: 0–1
- MNIST test accuracy: [96.92%]

### Model Persistence

The trained MNIST model was saved using Joblib as `digit_model.joblib` and tested in a fresh notebook.

The model expects a flattened 784-feature image with pixel values normalized between 0 and 1.

The saved model supports probability predictions and can be reused in a handwritten digit recognition web application.

### Key Learnings

- Fair model comparison using cross-validation
- Prevention of data leakage using pipelines
- Feature scaling and hyperparameter optimization
- Confusion matrix and misclassification analysis
- Working with higher-dimensional image datasets
- Saving and reusing trained machine learning models

### Next Step

Develop an interactive handwritten digit recognition web application using Gradio in Week 3.


## Week 3 — Draw-a-Digit Web App with Gradio

### Objective

Deploy the trained MNIST classifier as an interactive web application that recognizes handwritten digits from drawings and uploaded images.

### Features

- Interactive drawing canvas.
- Handwritten digit image upload.
- Top-three predictions with classification probabilities.
- Automatic grayscale conversion and background detection.
- Image resizing and pixel normalization.
- Optional digit cropping and centering.
- Friendly error handling for blank inputs and invalid images.
- Reuse of the previously trained MNIST model.

### Image Preprocessing Pipeline

User Input → Grayscale Conversion → Background Detection and Inversion → Optional Cropping and Centering → 28 × 28 Image → Normalization → 784 Features → Model Prediction

### Real-World Accuracy

The application was evaluated using 20 manually drawn digits, with two drawings per digit class.

| Configuration | Correct Predictions | Accuracy |
|---|---|---|
| Without centering | [14]/20 | [70]% |
| With centering | [17]/20 | [85]% |

### Run the Application

Install the required dependencies:

`pip install -r requirements.txt`

Start the application:

`python app (2).py`

Ensure that `digit_model.joblib` is present in the same directory as `app.py`.

### Technologies Used

Python, Gradio, NumPy, Pillow, Scikit-learn, Joblib and Google Colab.

### Key Learnings

- Deploying trained machine learning models.
- Processing real-world image inputs.
- Building interactive ML interfaces.
- Handling unexpected user inputs.
- Displaying classification probabilities.
- Understanding the difference between benchmark accuracy and real-world performance.

### Next Step

Extend the application with neural network-based handwritten digit recognition in Week 4.


### Limitations and Error Analysis

The model does not always classify manually drawn digits correctly due to variations in handwriting style, stroke thickness, digit size, and positioning.

Real-world drawings differ from the standardized MNIST training images, which can reduce classification accuracy. Cropping and centering were introduced to address these differences.

Future improvements include using Convolutional Neural Networks (CNNs) and data augmentation to improve generalization on real-world handwritten digits.


## Week 4 — CNN Capstone and Dual-Model Deployment

### Objective

Extend the existing handwritten digit recognition application with a Convolutional Neural Network (CNN) and compare traditional machine learning with deep learning on benchmark and real-world handwritten images.

### CNN Architecture

- Input: 28 × 28 grayscale image
- Conv2D: 32 filters, 3 × 3 kernel, ReLU
- MaxPooling2D: 2 × 2
- Conv2D: 64 filters, 3 × 3 kernel, ReLU
- MaxPooling2D: 2 × 2
- Flatten
- Dense: 128 neurons, ReLU
- Dropout: 0.3
- Output: 10 neurons, Softmax

### Training Configuration

- Dataset: MNIST
- Training samples: 54,000
- Validation samples: 6,000
- Test samples: 10,000
- Epochs: 5
- Batch size: 128
- Optimizer: Adam
- Loss function: Sparse Categorical Cross-Entropy

### Final Performance Comparison

| Model | MNIST Test Accuracy | Real-World Accuracy |
|---|---|---|
| Scikit-learn | [96.92]% | [90.2]% |
| Convolutional Neural Network | [99.05]% | [96.45]% |

Both models were evaluated on the same MNIST test set and the same 20 manually drawn digits. The CNN used more training images than the scikit-learn classifier, which should be considered when interpreting the performance difference.

### Application Features

- Interactive digit drawing canvas
- Image upload functionality
- Switch between CNN and traditional ML models
- Display top-three classification probabilities
- Automatic image preprocessing
- Digit cropping and centering
- Friendly error handling

### Training Results

![CNN Training Curves](cnn_training_curves.png)

![Model Comparison](model_comparison.png)

### How to Run Locally

1. Clone this repository.
2. Create and activate a Python virtual environment.
3. Install dependencies using `pip install -r requirements.txt`.
4. Ensure `digit_model.joblib` and `digit_cnn.keras` are present in the project directory.
5. Run `python app.py`.
6. Open the local Gradio URL displayed in the terminal.

### Future Improvements

- Data augmentation for handwriting variations.
- Improved image centering and stroke normalization.
- Experimentation with deeper CNN architectures.
- Fashion-MNIST clothing classification.
- Permanent cloud deployment.

### Conclusion

This four-week project demonstrates an end-to-end machine learning workflow, progressing from traditional image classification and model optimization to deep learning and interactive model deployment.

Developed as part of the SkillMe Machine Learning Virtual Internship — VisionAI: Local Computer Vision & Multi-Modal Intelligence Studio.
