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
