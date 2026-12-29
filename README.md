# Sentiment Analysis with Logistic Regression

Classifies reviews as **positive** or **negative** using bag-of-words features and logistic regression.

## Workflow

1. **Explore the data:** read full reviews, check class balance with `value_counts()`, and plot a histogram of review lengths.
2. **Clean the text:** `clean_text()` lowercases, removes `<br />` tags and apostrophes, replaces punctuation with spaces and collapses extra whitespace.
3. **Encode labels:** positive = 1, negative = 0.
4. **Split:** 80% train, 20% test (`random_state=42`, stratified by label).
5. **Vectorize:** `CountVectorizer(max_features=10000)`, fitted on the training text only.
6. **Train:** `LogisticRegression(max_iter=1000)`.
7. **Evaluate and predict:** test accuracy, plus `predict_sentiment()` for new sentences.

## Results

| Experiment | Test accuracy |
|---|---|
| Without stop word removal | **0.8746** |
| With stop word removal | 0.8698 |

Removing stop words lowered accuracy by 0.48 percentage points, so the better result comes from keeping them. A likely reason is that stop word lists can include negations such as "not" and "no", which carry sentiment.

## Setup

```bash
git clone <your-repo-url>
cd <your-repo-folder>
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

Then add the dataset (with `review` and `sentiment` columns) and run the notebook or script.

## Usage

After training:

```python
predict_sentiment("not bad at all")
# returns (label, probability)
```

## Limitations

- The model counts single words and ignores word order, so negations such as "not bad" may be misclassified.
- Sarcasm and mixed opinions are difficult for this approach.
- Every input is labelled positive or negative; there is no neutral class.

