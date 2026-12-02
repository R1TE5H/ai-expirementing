# AI Experimenting

Notebooks from learning AI and machine learning, mostly assignments from my **Artificial Intelligence Foundational Models** course. Each folder is one idea and has its own README explaining how it works.

```mermaid
flowchart LR
    A["basics<br/>tables and a first ML model"] --> B["word-2-vec<br/>words as vectors"] --> C["rag<br/>retrieval, LLMs and agents"] --> D["spark-word-2-vec<br/>Word2Vec and prediction with Spark"]
```

| Folder | Notebooks | What it covers |
|---|---|---|
| [basics](basics/) | `Learning_ML.ipynb`, `Assignment-1.ipynb` | A first scikit-learn decision tree, and reading, sorting and de-duplicating CSV data with plain Python |
| [word-2-vec](word-2-vec/) | `Assignment-2.ipynb` | Finding similar news headlines with Google's pre-trained Word2Vec vectors |
| [rag](rag/) | `Assignment-3.ipynb` | A Retrieval-Augmented Generation pipeline with FAISS, metadata filtering, a Hugging Face LLM and a tool-calling agent |
| [spark-word-2-vec](spark-word-2-vec/) | `Midterm-Assignment.ipynb` | My midterm: an AI traffic light coordinator idea, built as a Spark MLlib Word2Vec model that searches 100,000 traffic incident reports and a classifier that predicts which incidents cause long delays |

Each assignment also has its exported `.html` next to the notebook, so the outputs can be read without running anything.

## Running the notebooks

The notebooks were written in Google Colab and read their data from Google Drive (`/content/drive/MyDrive/Colab Notebooks/Data/`). To run one:

1. Open it in Colab (*File → Upload notebook*)
2. Put its data files at that path in your Drive, or change the path in the notebook
3. *Runtime → Run all*

Datasets that are too large for GitHub are linked from each folder's README instead of being included.

## Layout

```
basics/
├── Learning_ML.ipynb
├── Assignment-1.ipynb / .html
└── data/            music.csv, cb_sample.csv
word-2-vec/
└── Assignment-2.ipynb / .html
rag/
├── Assignment-3.ipynb / .html
└── data/crypto/     16 short cryptocurrency documents
spark-word-2-vec/
├── Midterm-Assignment.ipynb / .html
├── Midterm-ROI-Idea.pdf
└── data/            us_accidents_traffic_100k.csv
```
