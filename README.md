# Naive Bayes Classification

## Overview
This project implements the **Naive Bayes** algorithm, a probabilistic machine learning classifier based on Bayes' theorem. It is used to classify social network advertisement interactions, predicting whether a user will purchase an advertised product based on age and estimated salary.

## What is Naive Bayes?

### Definition
Naive Bayes is a supervised learning algorithm based on **Bayes' theorem** with the assumption of feature independence. It calculates the probability that a given data point belongs to a particular class by computing conditional probabilities.

**Mathematical Formula:**
$$P(C|X) = \frac{P(X|C) \cdot P(C)}{P(X)}$$

Where:
- **P(C|X)** = Posterior probability (probability of class C given feature X)
- **P(X|C)** = Likelihood (probability of feature X given class C)
- **P(C)** = Prior probability (probability of class C)
- **P(X)** = Evidence (total probability of feature X)

### The "Naive" Assumption
The algorithm assumes that all features are **conditionally independent** given the class label. This simplification makes the algorithm computationally efficient, though in reality, features may not be entirely independent.

## How Does Naive Bayes Work?

### Step-by-Step Process

1. **Calculate Prior Probabilities**: Compute P(C) for each class from the training data
   - P(Purchase) = Number of samples with Purchase / Total samples
   - P(No Purchase) = Number of samples without Purchase / Total samples

2. **Calculate Likelihood**: For each feature, compute P(X|C) using the Gaussian distribution
   - Assume features follow a normal distribution within each class
   - Formula: $P(X_i|C) = \frac{1}{\sqrt{2\pi\sigma_C^2}} e^{-\frac{(X_i - \mu_C)^2}{2\sigma_C^2}}$
   - Where μ_C is the mean and σ_C is the standard deviation of feature X_i in class C

3. **Calculate Posterior Probability**: Apply Bayes' theorem for each class
   - P(Purchase|X) = P(Age|Purchase) × P(Salary|Purchase) × P(Purchase)
   - P(No Purchase|X) = P(Age|No Purchase) × P(Salary|No Purchase) × P(No Purchase)

4. **Make Prediction**: Assign the sample to the class with the highest posterior probability
   - If P(Purchase|X) > P(No Purchase|X), predict Purchase
   - Otherwise, predict No Purchase

### Gaussian Naive Bayes (GaussianNB)
This project uses **Gaussian Naive Bayes**, which assumes that continuous features follow a Gaussian (normal) distribution. This is particularly useful for real-valued features like Age and Salary.

## Advantages of Naive Bayes

✓ **Fast and Efficient**: Low computational cost, works well with large datasets  
✓ **Works with High-Dimensional Data**: Suitable for text classification and high-dimensional datasets  
✓ **Good for Small Datasets**: Requires relatively little training data  
✓ **Probabilistic Output**: Provides probability estimates for predictions  
✓ **Handles Categorical and Numerical Data**: Flexible algorithm  

## Disadvantages of Naive Bayes

✗ **Independence Assumption**: Features are rarely truly independent in real-world data  
✗ **Zero Frequency Problem**: May struggle with features that don't appear in training data  
✗ **Sensitivity to Feature Scaling**: May require preprocessing for optimal results  
✗ **Suboptimal for Complex Relationships**: Simple model may underperform on complex decision boundaries  

## Applications

- **Text Classification**: Spam detection, sentiment analysis
- **Medical Diagnosis**: Disease prediction from symptoms
- **Recommendation Systems**: Content recommendation
- **Document Categorization**: Topic classification
- **Real-time Prediction**: Fast inference requirements

## Project Structure

```
Naive Bayes/
├── README.md                          # This file
├── Dockerfile                         # Docker container configuration
├── Python/
│   ├── naive_bayes.ipynb             # Jupyter notebook with full implementation
│   ├── naive_bayes.py                # Python script version
│   ├── app.py                        # Flask web application
│   └── Social_Network_Ads.csv        # Dataset
└── R/
    ├── naive_bayes.R                 # R implementation
    ├── classification_template.R     # Template file
    └── Social_Network_Ads.csv        # Dataset
```

## Dataset Description

**Social_Network_Ads.csv**
- **Age**: User's age in years
- **Estimated Salary**: User's estimated annual salary
- **Purchased**: Whether user clicked/purchased (0 = No, 1 = Yes)

## Implementation Details

### Libraries Used
- **scikit-learn**: Machine learning algorithms (GaussianNB, train_test_split, StandardScaler)
- **pandas**: Data manipulation and CSV handling
- **numpy**: Numerical computations
- **matplotlib**: Visualization of decision boundaries
- **Flask**: Web application framework (app.py)

### Model Pipeline

1. **Data Loading**: Read dataset using pandas
2. **Feature Extraction**: Separate features (Age, Salary) from target variable
3. **Train-Test Split**: 75% training, 25% testing
4. **Feature Scaling**: Standardize features using StandardScaler
5. **Model Training**: Fit GaussianNB classifier
6. **Evaluation**: Calculate accuracy, confusion matrix, and visualize results

## Usage

### Running the Jupyter Notebook
```bash
cd Python/
jupyter notebook naive_bayes.ipynb
```

### Running the Python Script
```bash
cd Python/
python naive_bayes.py
```

### Running the Flask Web Application
```bash
cd Python/
python app.py
```
Access at: `http://localhost:5000`

### Using Docker
```bash
# Build Docker image
docker build -t naive-bayes .

# Run container
docker run -p 5000:5000 naive-bayes
```

## Results

The model achieves high accuracy on the Social Network Ads dataset by learning the patterns in age and salary that correlate with ad purchases. The decision boundaries visualized in the notebook show how the algorithm separates the two classes.

## Formula Reference

**Bayes' Theorem:**
$$P(C|X) = \frac{P(X|C) \cdot P(C)}{P(X)}$$

**Gaussian Probability Density Function:**
$$f(x|\mu,\sigma^2) = \frac{1}{\sqrt{2\pi\sigma^2}} \exp\left(-\frac{(x-\mu)^2}{2\sigma^2}\right)$$

**Posterior Probability Calculation:**
$$P(C|X_1, X_2, ..., X_n) \propto P(X_1|C) \cdot P(X_2|C) \cdot ... \cdot P(X_n|C) \cdot P(C)$$

## License
This project is open source and available for educational and research purposes.
