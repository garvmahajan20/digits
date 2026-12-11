# Model Evaluation & Conclusion

## Performance Summary

| Model | Test Accuracy | Macro Precision | Macro Recall | Macro F1-Score |
| :--- | :---: | :---: | :---: | :---: |
| **Decision Tree** (`random_state=0`) | **0.84** (84%) | 0.84 | 0.84 | **0.84** |
| **Linear SVM** (`kernel="linear"`) | **0.98** (98%) | 0.98 | 0.98 | **0.98** |
| **RBF SVM** (`kernel="rbf"`) | **0.99** (99%) | 0.99 | 0.99 | **0.99** |

---

## Model-by-Model Review

### 1. Decision Tree (`DecisionTreeClassifier`)
* **Performance:** Achieved the lowest accuracy (**84%**) and macro F1 (**0.84**) across the 360 test samples.
* **Strengths:** Performed strongly on structurally distinct digits such as `0` (F1: 0.93), `4` (F1: 0.90), `5` (F1: 0.90), and `6` (F1: 0.89).
* **Weaknesses:** Struggled with digits sharing overlapping pixel strokes, notably `1` (F1: 0.75), `8` (F1: 0.75), and `9` (F1: 0.77). Axis-aligned splits on individual pixels overfit the training data and fail to capture spatial patterns across the 8×8 grid.

### 2. Linear Support Vector Machine (`SVC(kernel="linear")`)
* **Performance:** Achieved **98% accuracy** and **0.98 macro F1**, a 14-percentage-point jump over the Decision Tree.
* **Strengths:** Finding maximum-margin hyperplanes in the 64-dimensional pixel space generalized well across all classes without overfitting.
* **Weaknesses:** Made minor errors on visually similar curved digits (such as confusing `8`s with `1`s or `9`s) where linear boundaries cannot fully separate class overlaps.

### 3. RBF Support Vector Machine (`SVC(kernel="rbf")`)
* **Performance:** Best overall model with **99% accuracy** and **0.99 macro F1** (356/360 test samples classified correctly).
* **Strengths:** The non-linear Radial Basis Function kernel effectively captured complex, curved decision boundaries between digit classes in high-dimensional space.
* **Weaknesses:** Only 4 misclassifications occurred across the entire test set (`6 → 8`, `8 → 1`, and `9 → 8`), representing edge cases in handwriting variation.

---

## Final Verdict
**RBF SVM** is the recommended model for classifying handwritten digits on this dataset, offering the highest accuracy (99%) and the most balanced precision and recall across all ten digit classes.