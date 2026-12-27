# Yelp reviews and star ratings

How often does the tone of a Yelp review agree with its star rating? Across 229,130 reviews, VADER matched the rating category **71.45%** of the time. Always guessing positive would already get **67.92%**. The biggest blind spot was three-star reviews.

I adapted [adzict’s Yelp sentiment analysis](https://github.com/adzict/yelp_sentiment_analysis) to learn how to explore review data and evaluate text classifiers. This version includes a TextBlob comparison and notes on processing one-star reviews in batches with spaCy. The [original project](https://github.com/adzict/yelp_sentiment_analysis/tree/495261ccb049b0ad8703d034936f0ddb7ff320b0) also credits [awesomeahi95](https://github.com/awesomeahi95) for the classification helper that informed its implementation.

## Where the scores go wrong

The [sentiment notebook](Sentiment%20Analysis.ipynb) groups 1–2 stars as negative, 3 as neutral and 4–5 as positive. These are proxies for sentiment. Someone can praise the food and criticize the service in the same three-star review.

| Method | Rule for labeling the text | Agreement with stars |
| --- | --- | ---: |
| Majority baseline | Always positive | 67.92% |
| VADER | Negative below 0, positive at 0.5 or above, otherwise neutral | 71.45% |
| TextBlob | Negative below −0.1, positive above 0.1, otherwise neutral | 67.74% |

These figures come from the saved notebook outputs. The baseline uses the 155,617 positive reviews in the sample. Neither text scoring rule was trained on these reviews.

Of 35,268 three-star reviews, VADER labeled **28,449 positive** and only **3,487 neutral**. That gives it 9.89% recall for the neutral class. TextBlob caught 7,977 neutral reviews despite lower overall agreement. For a team looking for mixed feedback, that trade-off matters.

## Explore the notebooks

- [Business analysis](%20Business%20Case%20Data%20Analysis.ipynb) tracks review volume over time and explores words in 17,348 one-star reviews. The sample runs from March 2005 to January 2013. The category chart counts each business name once after filtering for one-star reviews. To compare complaint rates, use all reviews in each category as the denominator.
- [Data exploration and cleaning](Data%20preprocessing%20and%20EDA.ipynb) inspects the prepared business, review and user tables for missing values, duplicates and rating patterns.
- [Modeling and evaluation](Modeling%20and%20Evaluation.ipynb) explores TF-IDF word features and supervised classifiers. Treat this as unfinished. It fits the vectorizer and scaler again on test data, so feature columns can have different meanings across splits. Fit preprocessing inside each training fold and reuse the fitted pipeline for validation and testing before reporting model scores.

## Running locally

1. Clone with Git LFS and run `git lfs pull` from the repository root if the [prepared CSVs](data) contain pointer text. Start Jupyter from that directory.
2. For the VADER comparison, open the sentiment notebook and run through section 3.3. It uses pandas, NumPy, Matplotlib, seaborn, scikit-learn and NLTK with the VADER lexicon. The later TextBlob cells use TextBlob and tqdm. Review inline install and download commands before running cells.
3. For the business analysis, also provide spaCy with `en_core_web_sm` and tqdm.

The exploration and modeling notebooks contain machine-specific paths. Update the input paths and redirect the exploration notebook’s final CSV writes to a separate directory to preserve the prepared data. The modeling notebook also imports `Classification_py`, which is missing from this repository.
