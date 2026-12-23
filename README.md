# Iris Flower Classifier

A supervised machine learning project that classifies iris flowers into *setosa*, *versicolor*, or *virginica* from four sepal and petal measurements using scikit-learn.

**VirtualWorks AI & Machine Learning Internship — Task 1**

## Files in This Repository
- `iris_classifier.ipynb` — Complete, executed notebook with EDA, scatter plot, stratified 80/20 split, baseline, k-NN, decision tree, cross-validation, and confusion matrices.
- `outputs/iris_scatter.png` — Petal length vs petal width scatter plot coloured by species.
- `outputs/confusion_matrix.png` — Confusion matrix for the chosen model (Decision Tree).
- `outputs/confusion_matrix_knn.png` — Confusion matrix for k-NN (`k = 5`).
- `requirements.txt` — Python dependencies.

## How to Run
1. **Google Colab:** Upload `iris_classifier.ipynb` (`File > Upload notebook`) and click `Runtime > Run all`. No extra data files are needed because Iris ships with `scikit-learn`.
2. **Locally:**
   ```bash
   pip install -r requirements.txt
   jupyter notebook iris_classifier.ipynb
   ```

## Exploration
![Iris Scatter Plot](outputs/iris_scatter.png)

## Results (Test Set, 80/20 Stratified Split, `random_state=42`)
| Model | Test Accuracy | 5-Fold CV Accuracy (Train) |
|---|---|---|
| Baseline (`DummyClassifier`, most frequent) | 33.33% | — |
| k-Nearest Neighbours (`k = 5`, scaled) | 93.33% | 96.67% |
| Decision Tree (`max_depth = 3`) | **96.67%** | 93.33% |

### Confusion Matrix (Decision Tree — Chosen Model)
![Decision Tree Confusion Matrix](outputs/confusion_matrix.png)

## Conclusion
I chose the **Decision Tree (`max_depth = 3`)** for this test set because it achieved the highest test accuracy (**96.67%**, misclassifying only 1 *versicolor* sample as *virginica*) while remaining completely interpretable with clear threshold rules. Both models vastly outperform the 33.33% baseline, confirming that petal length and petal width cleanly separate *setosa* and mostly separate *versicolor* from *virginica*. Because the Iris test set has only 30 flowers, a single sample changes test accuracy by 3.3 percentage points; on 5-fold training cross-validation, scaled k-NN (`k = 5`) scored higher (96.67% vs 93.33%), so with more data I would compare both models again before deploying.
