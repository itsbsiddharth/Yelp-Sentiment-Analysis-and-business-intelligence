# Yelp reviews and star ratings

How closely does the language in a review match its star rating? I looked at individual reviews first, then grouped them by business.

## Where to start

- [Sentiment analysis](Sentiment%20Analysis.ipynb) compares VADER scores with review labels.
- [Business analysis](%20Business%20Case%20Data%20Analysis.ipynb) brings reviews, businesses and users together.
- [Preprocessing and exploration](Data%20preprocessing%20and%20EDA.ipynb) walks through the input tables.
- [Modeling and evaluation](Modeling%20and%20Evaluation.ipynb) builds TF-IDF features for classification.

## Running the notebooks

Start Jupyter in the repository root. The first two notebooks read the prepared CSVs from [data](data). If the files appear as Git LFS pointers, run `git lfs pull` first.

The last two notebooks use paths from my laptop. Update those paths before running them. The modeling notebook also imports `Classification_py`, a local helper missing from this repo.
