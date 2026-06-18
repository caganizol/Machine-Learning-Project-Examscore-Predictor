[README_EEE485.md](https://github.com/user-attachments/files/29109990/README_EEE485.md)
# Student Exam Score Prediction from Performance Factors

This repository contains the final project implementation and report for **EEE-485 Statistical Learning and Data Analysis**.

The project focuses on a supervised regression task: predicting students' **Exam_Score** values using academic, social, and personal performance-related features from the **Student Performance Factors** dataset.

All machine learning algorithms were implemented manually in Python using mainly **NumPy** and **Pandas**, without relying on high-level machine learning libraries such as scikit-learn.

## Project Overview

The original project idea used the **Student Depression and Lifestyle 100k** dataset. However, early experiments showed that the available lifestyle-related features had very weak predictive power for academic performance. The best regression result on that dataset achieved only:

```text
R² = 0.052
```

Because the models mostly predicted values near the mean CGPA, the dataset was changed to **Student Performance Factors**, which contains more directly relevant academic features such as:

- Attendance
- Hours Studied
- Previous Scores
- Tutoring Sessions
- Parental Involvement
- Access to Resources

The final goal is to compare multiple manually implemented regression algorithms and evaluate which method predicts exam scores most effectively.

## Dataset

The revised dataset is:

```text
Student Performance Factors
```

Dataset properties:

```text
Number of samples: 6,607
Target variable: Exam_Score
Target range: 55 to 101
Mean Exam_Score: 67.24
Standard deviation: 3.89
```

The target variable is:

```text
Exam_Score
```

## Features

The dataset includes academic, social, and personal features such as:

| Feature | Description |
|---|---|
| `Hours_Studied` | Number of hours studied per week |
| `Attendance` | Percentage of classes attended |
| `Previous_Scores` | Scores from previous exams |
| `Parental_Involvement` | Level of parental involvement |
| `Access_to_Resources` | Availability of educational resources |
| `Motivation_Level` | Student motivation level |
| `Tutoring_Sessions` | Number of tutoring sessions |
| `Family_Income` | Family income level |
| `Teacher_Quality` | Quality of teachers |
| `Peer_Influence` | Peer effect on academic performance |
| `Physical_Activity` | Weekly physical activity |
| `Learning_Disabilities` | Whether the student has learning disabilities |
| `Parental_Education_Level` | Highest parental education level |
| `Distance_from_Home` | Distance from home to school |
| `Extracurricular_Activities` | Participation in extracurricular activities |
| `Internet_Access` | Whether the student has internet access |

During preprocessing, low-contribution features were removed:

```text
Gender
School_Type
Sleep_Hours
```

After preprocessing, the final model uses **16 input features**.

## Preprocessing

The preprocessing pipeline includes:

1. Removing missing values
2. Binary encoding for Yes/No variables
3. Encoding gender and school type
4. Ordinal encoding for ranked categorical features
5. Dropping low-impact features
6. Separating input features and target variable
7. Min-max normalization of input features
8. 5-fold cross-validation using a fixed random seed

Binary mappings include:

```text
No  -> 0
Yes -> 1
```

Ordinal mappings include:

```text
Low    -> 0
Medium -> 1
High   -> 2
```

Other ordinal encodings:

```text
Peer_Influence:
Negative -> 0
Neutral  -> 1
Positive -> 2

Distance_from_Home:
Near     -> 0
Moderate -> 1
Far      -> 2

Parental_Education_Level:
High School  -> 0
College      -> 1
Postgraduate -> 2
```

## Implemented Algorithms

### 1. Multiple Linear Regression

Linear Regression is used as the baseline model. It predicts exam scores using a linear combination of input features.

The model is trained manually using gradient descent.

Main reason for inclusion:

- Simple and interpretable
- Computationally efficient
- Well-suited for strong linear predictors such as `Attendance` and `Hours_Studied`

### 2. Neural Network / MLP

A manually implemented Multilayer Perceptron is used to capture nonlinear relationships.

Final architecture:

```text
16 -> 64 -> 32 -> 1
```

The model uses:

- ReLU activation in hidden layers
- Linear output for regression
- Mean Squared Error loss
- He initialization
- Manual backpropagation
- 5-fold cross-validation

### 3. K-Nearest Neighbors Regression

KNN Regression is implemented manually using Euclidean distance.

The model predicts each test sample by averaging the target values of its nearest neighbors.

Tested k values:

```text
3, 5, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 20, 25
```

Best result:

```text
k = 16
```

### 4. Decision Tree Regression

A manual Decision Tree Regressor is implemented by recursively splitting the dataset based on feature thresholds.

The split criterion is weighted Mean Squared Error.

Tuned hyperparameters:

```text
max_depth
min_samples_leaf
```

Best configuration:

```text
max_depth = 12
min_samples_leaf = 20
```

## Cross-Validation

All final models are evaluated using **5-fold cross-validation**.

The dataset is shuffled using:

```text
random seed = 42
```

Each fold is used once as the test set, and the remaining four folds are used for training.

Evaluation metrics:

```text
RMSE
MAE
R²
Training time
```

## Final Results

| Algorithm | R² | RMSE | MAE | Time (s) |
|---|---:|---:|---:|---:|
| Multiple Linear Regression | 0.7209 | 2.0707 | 0.4826 | 4.5337 |
| Improved Neural Network / MLP | 0.7091 | 2.1136 | 0.5909 | 998.4233 |
| KNN Regression, k = 16 | 0.4481 | 2.9104 | 1.8299 | 3.8605 |
| Decision Tree, depth = 12, leaf = 20 | 0.5426 | 2.6476 | 1.5369 | 4.8470 |

## Main Findings

The best-performing model is **Multiple Linear Regression**, with:

```text
R² = 0.7209
RMSE = 2.0707
MAE = 0.4826
```

Although the MLP has higher modeling capacity, it does not outperform Linear Regression after 5-fold cross-validation. This suggests that the dataset is mostly explained by strong linear predictors.

The most important predictors are:

- Attendance
- Hours Studied
- Previous Scores

KNN performs worse due to the curse of dimensionality in the 16-dimensional feature space. Decision Tree Regression performs better than KNN but still underperforms compared with Linear Regression and MLP because threshold-based splits are less efficient for mostly linear relationships.

## Repository Structure

```text
.
├── codeml.txt                         # Python source code
├── Final_report_Cagan_Izol.pdf        # Final project report
├── StudentPerformanceFactors.csv      # Dataset file, required to run the code
└── README.md
```

> The dataset CSV is not included unless you upload it separately. The code expects the file name `StudentPerformanceFactors.csv`.

## How to Run

1. Install Python.
2. Install the required packages:

```bash
pip install numpy pandas
```

3. Place the dataset file in the same directory as the code:

```text
StudentPerformanceFactors.csv
```

4. Run the Python script.

If the code is saved as `main.py`:

```bash
python main.py
```

If the code is stored in `codeml.txt`, rename it first:

```bash
mv codeml.txt main.py
python main.py
```

## Requirements

```text
Python 3.x
NumPy
Pandas
```

The implementation avoids advanced machine learning libraries and manually implements the learning algorithms.

## Notes

- The code uses `df.dropna()` to remove missing rows.
- All input features are normalized using min-max scaling.
- The random seed is fixed to 42 for reproducibility.
- The project is intended for educational purposes and demonstrates manual implementation of machine learning methods.

## Author

**Çağan İzol**  
Bilkent University  
Department of Electrical and Electronics Engineering  
EEE-485 Statistical Learning and Data Analysis

## License

This repository is intended for academic and educational use.  
You may add an open-source license such as MIT if you want others to use or modify the code.
