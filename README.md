# Handwritten Digit Classification Using KNN

## Project Overview

A machine learning project developed as part of the SkillMe Machine Learning Internship to classify handwritten digits using the K-Nearest Neighbors (KNN) algorithm.

## Dataset

- Dataset: Scikit-learn Digits Dataset
- Total samples: 1,797
- Image size: 8 × 8 pixels
- Number of features: 64
- Classes: Digits 0–9
- Training-testing split: 80:20

## Technologies Used

- Python
- NumPy
- Pandas
- Matplotlib
- Scikit-learn
- Google Colab

## Methodology

1. Load and explore the digits dataset.
2. Visualize handwritten digit images.
3. Split the dataset into training and testing sets.
4. Train a K-Nearest Neighbors classifier.
5. Compare different values of K.
6. Evaluate model accuracy.
7. Visualize correct and incorrect predictions.

## Results

| Number of Neighbors (K) | Test Accuracy |
|---|---|
| 1 | 97.78% |
| 3 | 98.33% |
| 5 | 98.61% |
| 9 | 98.06% |

**Best performing K:** 5

**Best observed test accuracy:** 98.61%

## Conclusion

The KNN classifier successfully classified handwritten digits, achieving a best observed test accuracy of 98.61%. The project demonstrates image classification, hyperparameter comparison, model evaluation and prediction visualization.

## Future Improvements

- Use cross-validation for hyperparameter selection.
- Compare KNN with SVM and Random Forest.
- Evaluate performance on larger image datasets.
