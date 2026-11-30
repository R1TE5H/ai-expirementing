# Basics

Two starter notebooks: a first machine learning model, and Assignment 1 on working with CSV data in plain Python.

| Notebook | Data |
|---|---|
| `Learning_ML.ipynb` | `data/music.csv`: 17 people with their age, gender and favourite music genre |
| `Assignment-1.ipynb` (outputs in `Assignment-1.html`) | `data/cb_sample.csv`: 99 Crunchbase companies whose names start with "Event" |

---

## Learning_ML: predicting music genre with a decision tree

A small classification model: given a person's age and gender, predict the music genre they like.

```mermaid
flowchart LR
    A["music.csv<br/>age, gender, genre"] --> B["X = age, gender<br/>y = genre"]
    B --> C["train_test_split<br/>80% train, 20% test"]
    C --> D["DecisionTreeClassifier<br/>fit on the training rows"]
    D --> E["predict the test rows"]
    E --> F["accuracy_score"]
    D --> G["export_graphviz<br/>music-recommender.dot"]
```

How it works:

1. **Inputs and outputs**: `X` is every column except `genre`, the features the model learns from. `y` is `genre`, the answer it learns to predict
2. **Train/test split**: 20% of the rows are held back, so the model is scored on people it hasn't seen during training
3. **Decision tree**: the model learns a series of yes/no questions about age and gender that split the training rows into groups who like the same genre
4. **Evaluation**: `accuracy_score` compares the predicted genres with the real ones. The saved run scored 0.5, meaning 2 of the 4 test rows were right. With only 17 rows the test set is tiny, so the score changes a lot from run to run
5. **Visualising the tree**: `export_graphviz` writes the tree to a `.dot` file that Graphviz can draw. The saved output of that cell still shows an error from an earlier version of the line (`field=True` instead of `filled=True`); the code is fixed but wasn't re-run. Saving and loading the trained model with `joblib` is in the notebook but commented out

---

## Assignment 1: CSV data as dictionaries, sorted lists and sets

Loading a CSV with Python's built-in `csv` module, sorting the rows, and removing duplicates with a set.

```mermaid
flowchart TD
    A["cb_sample.csv in Google Drive"] --> B["pandas DataFrame<br/>quick look at the data"]
    A --> C["csv.DictReader<br/>list of 99 dictionaries"]
    C --> D["sorted with a lambda on int of rank<br/>top 3 and bottom 3"]
    C --> E["each dictionary to a tuple of tuples<br/>added to a set"]
    E --> F["duplicates removed<br/>99 rows to 86"]
    F --> G["back to a DataFrame"]
```

How it works:

1. **Reading**: pandas shows the table quickly, and `csv.DictReader` turns each row into a dictionary keyed by the column names (`name`, `city`, `region`, `country`, `category_list`, `rank`, ...)
2. **Sorting**: `sorted(city_data, key=lambda row: int(row['rank']))` sorts by Crunchbase rank. The rank is stored as text, so it is converted to `int` first, otherwise `"100"` would come before `"42"`. A lower number is a better rank, so the best-ranked companies come first:

   | | Top 3 | Bottom 3 |
   |---|---|---|
   | 1 | Eventory (42,409) | Eventovenues (762,341) |
   | 2 | Eventjoy (48,086) | EventLoud (765,728) |
   | 3 | Eventopedia (50,296) | eventinformation.dk (767,439) |

3. **Removing duplicates with a set**: a dictionary can't go into a set because it can change (it isn't hashable). Turning each one into a tuple of `(key, value)` pairs makes it hashable, and the set keeps only one copy of rows that are identical: 99 rows become 86. Sets have no order, so the final table is no longer sorted

## Running

Open the notebook in Google Colab. `Assignment-1.ipynb` reads `/content/drive/MyDrive/Colab Notebooks/Data/cb_sample.csv` and `Learning_ML.ipynb` reads `music.csv` from the top of My Drive, so copy the files from `data/` to those places or change the paths.
