# Message Spam Classification: KNN vs SVM vs Naive Bayes

This project classifies messages as **spam** or **genuine** using three machine learning models: K-Nearest Neighbors (KNN), Support Vector Machine (SVM) and Naive Bayes. It compares them using accuracy, precision, recall and F1 score.

## Files

| File | Description |
|---|---|
| `Project_4.ipynb` | Notebook with all code, outputs and written answers |
| `Message_Intelligence_Dataset_5200.csv` | Dataset (5,200 messages, 16 columns) |
| `README.md` | This file |

## Dataset

- **Rows:** 5,200 messages (4,227 genuine and 973 spam, about 18.7% spam)
- **Target:** `spam_label` (1 = spam, 0 = genuine)
- **Input features (12):** `message_length`, `word_count`, `num_urls`, `num_digits`, `num_special_chars`, `spam_keyword_score`, `legit_keyword_score`, `sender_activity_score`, `sender_account_age_days`, `messages_sent_last_24h`, `hour_of_day`, `day_of_week`
- **Not used as features:** `message_id` (identifier), `message_text` (raw text, used only for the word-probability examples) and `timestamp` (hour and day are already separate columns)

## Steps

1. **Preprocessing**
   - Missing values in `sender_activity_score` (106), `sender_account_age_days` (113) and `messages_sent_last_24h` (162) were filled with the median.
   - The data was split 80:20 (`random_state=42`, stratified), giving 4,160 training and 1,040 test rows.
   - 11 features were scaled with `StandardScaler`. `num_urls` only has 0 and 1, so it was left unscaled.
   - The imputer and scaler were fitted on the training data only, to avoid data leakage.
2. **KNN:** tested K values from 1 to 40 and the Euclidean and Manhattan distance metrics.
3. **SVM:** tested linear and RBF kernels and looked at support vectors and margin width.
4. **Naive Bayes:** Gaussian Naive Bayes on the numeric features, plus manual word probabilities and Bayes' theorem on the message text.
5. **Evaluation:** all models were compared on the test set.

## Results

| Model | Accuracy | Precision | Recall | F1 Score |
|---|---|---|---|---|
| KNN (K=5) | 1.0 | 1.0 | 1.0 | 1.0 |
| SVM (Linear) | 1.0 | 1.0 | 1.0 | 1.0 |
| Naive Bayes | 1.0 | 1.0 | 1.0 | 1.0 |

Other findings:

- KNN with K = 7 or higher missed 1 spam message (recall 0.9949). Precision stayed at 1.0 for every K.
- Euclidean and Manhattan distance gave the same results at K = 21.
- The linear SVM used 12 support vectors with a margin width of about 1.86. The RBF SVM used 147.

## Key observations

- All three models scored perfectly because the classes are very easy to separate. `num_special_chars` is 0 for every genuine message and 1 or 2 for every spam message.
- Real-world messages are messier, so performance in practice is likely to be lower.
- **Recommendation:** Linear SVM, because it performs perfectly with few support vectors and its feature weights can be explained. Naive Bayes is a good quick baseline.

## How to run

1. Install the requirements:
   ```
   pip install pandas numpy scikit-learn
   ```
2. Put the dataset in the same folder as the notebook and update the file path in the `pd.read_csv(...)` cell if needed.
3. Open `Project_4.ipynb` and run all cells from top to bottom. Run each cell only once, because re-running the scaling cell scales the data again.

## Tools used

Python, pandas, NumPy, scikit-learn
