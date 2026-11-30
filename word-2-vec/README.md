# Word2Vec: Finding Similar News Headlines

Assignment 2. Uses Google's pre-trained Word2Vec model to find the Tesla news headlines closest in meaning to a chosen headline.

| | |
|---|---|
| Notebook | `Assignment-2.ipynb` (outputs in `Assignment-2.html`) |
| Model | `GoogleNews-vectors-negative300`: about 3 million words and phrases, each a vector of 300 numbers, trained on about 100 billion words from Google News |
| Data | Webz.io Tesla news, `webzio_tesla.json` (JSON Lines, 4,039 articles) |
| Libraries | `gensim`, `pandas`, `numpy`, `re`, `json` |

## How it works

```mermaid
flowchart TD
    M["GoogleNews-vectors-negative300.bin.gz"] -->|KeyedVectors.load_word2vec_format| KV["Word2Vec model<br/>3M words x 300 numbers"]
    J["webzio_tesla.json<br/>one article per line"] -->|json.loads line by line| DF["DataFrame of 4,039 articles"]
    DF --> CL["clean the titles<br/>remove publisher endings like Flipboard or WSJ"]
    CL --> DD["drop duplicate titles<br/>4,039 to 3,112"]
    DD --> TK["split titles into words<br/>keep only words the model knows"]
    KV --> TK
    S["chosen title<br/>Tesla Sales Forecasts for Q2: 440,000–450,000 Deliveries"] --> TK
    TK --> SIM["n_similarity between the chosen title<br/>and every other title"]
    SIM --> R["sort by similarity<br/>show the top 50 and top 10"]
```

1. **Loading the model**: `KeyedVectors.load_word2vec_format(..., binary=True)` loads the 300-number vector for every word and phrase. `most_similar('Tesla')` is a quick check that it loaded correctly (it returns `Tesla_Motors`, `Tesla_Roadster`, ...)
2. **Loading the news**: the file is JSON Lines (one JSON article per line), so it is read line by line with `json.loads` instead of `json.load`
3. **Cleaning**: many headlines repeat, either exactly or with the publisher's name added at the end (`| Flipboard`, `- WSJ`). A regular expression removes those endings, and duplicates are dropped on a lowercase copy, leaving 3,112 unique titles
4. **Tokenizing**: punctuation is stripped and only words the model knows are kept. Very common words like *a*, *and* and *of* are not in the Google News vocabulary, and neither are numbers, so they drop out automatically. The chosen title becomes `['Tesla', 'Sales', 'Forecasts', 'for', 'Q2', 'Deliveries']`
5. **Comparing**: `n_similarity` averages the word vectors of each title into one vector, then measures the cosine similarity between the two averages

### How two titles are compared

```mermaid
flowchart LR
    A["Tesla Sales Forecasts for Q2 ... Deliveries"] --> A1["one vector per known word"] --> A2["average<br/>one 300-number vector"]
    B["Sales of Tesla EVs Made in China Soar"] --> B1["one vector per known word"] --> B2["average<br/>one 300-number vector"]
    A2 --> C{"cosine similarity"}
    B2 --> C
    C --> D["0.6646"]
```

A cosine similarity of 1 means the two vectors point the same way (very similar meaning), and a value near 0 means they are unrelated.

## Results

The 10 most similar headlines to *Tesla Sales Forecasts for Q2: 440,000–450,000 Deliveries*:

| # | Similarity | Headline |
|---|---|---|
| 1 | 0.6646 | Sales of Tesla EVs Made in China Soar |
| 2 | 0.6632 | Tesla China Sales Eke Higher In May. TSLA Stock Doubles Since January Lows |
| 3 | 0.6627 | Tesla Cuts Model S & Model X Prices by $8,500 in Q2 Inventory Push |
| 4 | 0.6587 | Tesla China Sales Eke Higher In May. TSLA Doubles Since January Lows |
| 5 | 0.6570 | Tesla Powers Ahead As Made-In-China Sales Surge 142% In May - Tesla (NASDAQ:TSLA) |
| 6 | 0.6453 | EVgo Announces Plans to Expand NACS Deployments; Recent Announcements by Tesla, GM, and Ford ... |
| 7 | 0.6435 | Tesla Powers Ahead As Made-In-China Sales Surge 142% In May |
| 8 | 0.6409 | Tesla Vehicle Discounts Prioritize Market Share Ahead Of Profit Toward A Strong Q2 Finish |
| 9 | 0.6367 | Tesla Stock Up After It Raises Prices. EV Demand Might Be Improving. |
| 10 | 0.6289 | Global New Energy Vehicle Sales Reach 2.656 Million Units in Q1, Tesla Reclaim Market Share, Says TrendForce |

Observations:

- The top results are about Tesla's sales and quarterly numbers, the same topic as the chosen title, even when they use different words ("Soar", "Surge", "Inventory Push"). Word2Vec matches meaning, not just exact words
- Almost every title contains "Tesla", which pushes all the scores up, so the top 50 fall in a narrow range (about 0.66 to 0.58)
- Some matches are only loosely related. #46 is about Tesla selling its Bitcoin, which matched on "Sales", and several stock market titles matched mostly on "Forecasts"
- Averaging word vectors loses word order and context, and long titles can score high because many related words get blended together
- A few near-duplicate headlines are still in the list (#5 and #7) because they only differ by an extra ending

## Getting the data

Neither file is in this repository: the model is about 1.6 GB, over GitHub's 100 MB file limit, and the news articles belong to their publishers.

- **Word2Vec model**: from the original [word2vec project](https://code.google.com/archive/p/word2vec/), or in Python with `gensim.downloader.load("word2vec-google-news-300")`
- **News articles**: Webz.io's [free news datasets](https://github.com/Webhose/free-news-datasets) (subject to their terms of use)

The notebook expects both in `/content/drive/MyDrive/Colab Notebooks/Data/`.
