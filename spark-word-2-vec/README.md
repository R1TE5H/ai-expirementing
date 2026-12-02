# Spark Word2Vec: Searching and Scoring Traffic Incident Reports

Midterm. Turns my "ROI for AI" idea, an AI traffic light coordinator, into a Spark MLlib pipeline: a Word2Vec model finds the traffic incident reports closest in meaning to a search query, and a classifier predicts which incidents will cause long delays.

| | |
|---|---|
| Notebook | `Midterm-Assignment.ipynb` (outputs in `Midterm-Assignment.html`) |
| Write-up | `Midterm-ROI-Idea.pdf`: the ROI idea and how it's implemented here |
| Model | Spark MLlib `Word2Vec` trained on the reports (100 numbers per word, 7,081-word vocabulary) and `LogisticRegression` |
| Data | US Accidents (2016-2023), a random sample of 100,000 incident reports, `data/us_accidents_traffic_100k.csv` |
| Libraries | `pyspark`, `numpy`, `pandas` |

## The idea

An AI traffic light coordinator that predicts traffic flow from events, the time of day and car/pedestrian polling, and changes the lights before a build-up of cars forms. It would be sold to cities, and if a city doesn't buy, the same predictions could power a navigation app.

The real inputs (cell tower data, event catalogs, cameras) aren't public, so this uses the closest public dataset with the same shape as the Crunchbase file from class. Each US Accidents report has a short `Description` written by a traffic service, the local `Start_Time`, whether a `Traffic_Signal`, `Junction` or `Crossing` is nearby, and a `Severity` from 1 (short delay) to 4 (long delay).

## How it works

```mermaid
flowchart TD
    D["us_accidents_traffic_100k.csv<br/>100,000 reports"] -->|spark.read.csv| DF["Spark DataFrame"]
    DF --> CL["clean<br/>drop empty descriptions, fix HTML codes,<br/>build a title from street, city and time"]
    CL --> TK["RegexTokenizer + StopWordsRemover<br/>description to a list of words"]
    TK --> W2V["Word2Vec<br/>100 numbers per word, 5 passes"]
    W2V --> V["model.transform<br/>average the word vectors of each report"]
    Q["search query<br/>stationary queueing traffic lanes blocked"] -->|same steps| QV["query vector"]
    V --> SIM["cossim in a Spark udf<br/>score all 100,000 reports"]
    QV --> SIM
    SIM --> R["sort by similarity<br/>show the top 50"]
    V --> LR["LogisticRegression<br/>+ hour, weekend, nearby signal, junction, crossing"]
    LR --> P["high impact or not<br/>Severity 3-4 = long delay"]
```

1. **Loading the data**: `spark.read.csv` with `quote` and `escape` set to `"`, because some descriptions have commas inside quotes
2. **Cleaning**: reports with an empty description are removed, 173 descriptions with the HTML code `&amp;` are fixed, and each report gets a `title` (street, city and start time) that plays the role of the company name in the Crunchbase file
3. **Tokenizing**: same as the template. `RegexTokenizer` splits each description into words with `r'\w+'` (a raw string, which removes the warning the template showed), and `StopWordsRemover` drops words like *to*, *on* and *at*
4. **Training Word2Vec**: 100 numbers per word and a minimum of 5 appearances, like the template, plus `maxIter=5` because the descriptions are short (about 10 words after cleaning) and `seed=42` so the results repeat
5. **Searching**: the query goes through the same steps, and the template's `cossim` function runs inside a Spark `udf` over **all** 100,000 reports (the template only used the first 30,000)
6. **Evaluating**: six test queries, each with a keyword pattern written before looking at the results, scored with precision@50
7. **Predicting**: `LogisticRegression` on the Word2Vec vector of the description plus the hour, weekend and nearby signal, junction or crossing. Only about 1 in 5 reports are high impact, so each training row gets a class weight. 80/20 train/test split

### How a report is scored

```mermaid
flowchart LR
    A["stationary queueing traffic lanes blocked"] --> A1["one vector per word"] --> A2["average<br/>one 100-number vector"]
    B["Two lanes blocked and queueing traffic<br/>due to accident on I-75 Northbound at I-24"] --> B1["one vector per word"] --> B2["average<br/>one 100-number vector"]
    A2 --> C{"cosine similarity"}
    B2 --> C
    C --> D["0.7761"]
```

## Results

The 10 most similar reports to *stationary queueing traffic lanes blocked*:

| # | Similarity | Title | Description |
|---|---|---|---|
| 1 | 0.7761 | I-75 S \| Chattanooga, TN \| 2018-02-04 10:19 | Two lanes blocked and queueing traffic due to accident on I-75 Northbound at I-24. |
| 2 | 0.7700 | GA-400 S \| Atlanta, GA \| 2016-11-15 18:29 | Lane blocked and queueing traffic due to accident on US-19 Northbound in Atlanta. |
| 3 | 0.7623 | I-5 N \| Seattle, WA \| 2018-03-15 09:25 | Two lanes blocked and queueing traffic due to accident on I-5 Northbound before Seneca St. |
| 4 | 0.7592 | Main St \| Bellevue, WA \| 2018-12-12 07:32 | Two lanes blocked and queueing traffic due to accident on I-405 Northbound at Main St. |
| 5 | 0.7550 | I-610 E \| Houston, TX \| 2016-11-08 18:55 | Two lanes blocked queueing traffic and left hand shoulder blocked due to accident on I-610 Eastbound at Shepherd Dr. |
| 6 | 0.7473 | E Princeton St \| Orlando, FL \| 2020-08-21 05:22 | Two lanes blocked and queueing traffic due to accident on I-4 Westbound at Princeton St. |
| 7 | 0.7458 | Seminary Rd \| Alexandria, VA \| 2017-06-29 13:21 | Three lanes blocked slow traffic and left hand shoulder blocked due to accident on I-395 Southbound at Exit 4 Seminary Rd. |
| 8 | 0.7438 | I-45 S \| Houston, TX \| 2016-11-18 19:18 | Two lanes blocked and slow traffic due to accident on I-10 Westbound before Exit 768A I-45. |
| 9 | 0.7435 | I-10 W \| Houston, TX \| 2017-01-05 19:14 | Queueing traffic and left lane blocked due to accident on I-10 Westbound at Kirkwood Rd. |
| 10 | 0.7405 | New York Trwy N \| Highland Mills, NY \| 2017-02-26 14:15 | Queueing traffic and left lane blocked due to accident on I-87 Northbound after Smith Clove Rd. |

Test queries, top 50 each. The base rate is the share of all reports that match the query's keyword pattern (what random picks would score), and high impact is the share of the top 50 with Severity 3-4 (19.6% across all reports):

| Query | Precision@50 | Base rate | High impact |
|---|---|---|---|
| stationary queueing traffic lanes blocked | 1.00 | 0.382 | 0.80 |
| road closed detour | 0.94 | 0.071 | 0.52 |
| jackknifed truck overturned | 0.88 | 0.004 | 0.36 |
| lane blocked right shoulder | 1.00 | 0.253 | 0.88 |
| pedestrian struck in crosswalk | 0.26 | 0.000 | 0.00 |
| traffic signal out at intersection | 0.10 | 0.001 | 0.32 |

Predicting high-impact incidents on 20,037 test reports:

| AUC | Accuracy | Precision | Recall |
|---|---|---|---|
| 0.931 | 0.844 | 0.564 | 0.891 |

Observations:

- Word2Vec learned how the reports describe a build-up of cars: *stationary* is closest to *slow* (0.91) and *queuing* (0.80). Further down the list are road numbers and single letters, because road names make up a big part of the vocabulary
- Every one of the top 50 describes blocked lanes, and almost all also mention queueing or slow traffic. They come from 16 states and from 2016 to 2022, so the matches are about meaning, not one place or time
- Queries in the reports' own words worked well, and the search found high-impact incidents without ever looking at `Severity` (80% of the build-up results against 19.6% overall)
- The pedestrian and traffic signal queries failed. Fewer than 1 in 1,000 reports use those words, so the model had nothing to learn from. Incident reports talk about highways and lanes, not lights and pedestrians, so the coordinator would still need the cameras and cell tower polling from the original idea
- The model caught 89% of the high-impact reports, but only 56% of its alerts were real. For a traffic light that's the right trade-off, since missing a long delay costs more than changing a light for nothing. Accuracy is only a little better than always guessing "low impact" (about 0.80), so AUC and recall are the numbers to watch
- The three traffic feeds grade severity differently (Source1 marks 8% of its reports as high impact, Source2 34%) and word their reports differently, so part of what the model learns is which feed wrote the report. A real system should use measured delay from cell tower or GPS data as the label

## Getting the data

The sample used here is in `data/us_accidents_traffic_100k.csv` (100,000 rows, 15 columns, about 19 MB). It was drawn with `random_state=42` from a public 386,420-row random sample of the March 2023 release, keeping 15 of the 46 columns.

- **Full dataset**: [US Accidents (2016-2023)](https://www.kaggle.com/datasets/sobhanmoosavi/us-accidents) on Kaggle, about 7.7 million reports, licensed CC BY-NC-SA 4.0
- **Citation**: Moosavi, Samavatian, Parthasarathy and Ramnath, [*A Countrywide Traffic Accident Dataset*](https://arxiv.org/abs/1906.05409) (2019), and [*Accident Risk Prediction based on Heterogeneous Sparse Data*](https://arxiv.org/abs/1909.09638) (ACM SIGSPATIAL 2019)

The notebook expects the CSV in `/content/drive/MyDrive/Colab Notebooks/Data/`.
