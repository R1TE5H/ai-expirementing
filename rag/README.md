# RAG: Retrieval-Augmented Generation with Metadata Filtering and an Agent

Assignment 3. A RAG pipeline over a small set of cryptocurrency documents, built up from a reference notebook in four steps:

| Requirement | How it's done |
|---|---|
| Own documents | 16 `.txt` files in `data/crypto/`, with the text extracted from each file |
| Hugging Face models | `all-mpnet-base-v2` for embeddings (instead of `all-MiniLM-L6-v2`) and `Qwen2.5-Instruct` as the LLM (instead of `flan-t5-base`) |
| Metadata filtering | every chunk stores a `source` and `date`, and FAISS is restricted to the matching chunks **before** it ranks them |
| Agent | the LLM gets a search tool and decides for each question whether to search, with what query and which filters |

Notebook: `Assignment-3.ipynb` (outputs in `Assignment-3.html`). Everything runs on free, open models, with no API keys.

## The documents

Each file starts with a small header and then the text:

```
Title: Bitcoin Basics
Source: guide
Date: 2026-11-27

Bitcoin is a decentralized digital currency described in a 2008 white paper...
```

- **7 `guide` documents** explain concepts: Bitcoin, Ethereum and smart contracts, proof of work vs proof of stake, stablecoins, wallets and private keys, DeFi, and layer 2 scaling
- **9 `news` documents** cover dated events from 2022-11-11 (FTX bankruptcy) to 2025-07-18 (the GENIUS Act), including the spot bitcoin and ether ETFs, the 2024 halving, the Dencun and Pectra upgrades, and the EU's MiCA rules

They are short summaries written for this project.

## Building the index

```mermaid
flowchart LR
    F["16 .txt files<br/>Title, Source, Date + text"] --> L["load_document<br/>header lines to fields"]
    L --> C["chunk_text<br/>60 words, 15 overlap<br/>41 chunks"]
    C --> M["each chunk keeps<br/>title, source and date"]
    M --> E["all-mpnet-base-v2<br/>title + chunk to a 768-number vector"]
    E --> I[("FAISS IndexFlatIP<br/>cosine similarity")]
```

- **Chunking**: overlapping 60-word chunks, so a sentence on a chunk boundary keeps its context. Each chunk copies its document's `source` and `date`
- **Embeddings**: the title is added in front of each chunk before embedding, so a chunk from the middle of a document still says what it is about. Vectors are normalized, so the inner product that `IndexFlatIP` computes is the cosine similarity
- **IDs**: a chunk's position in the `chunks` list is also its id in FAISS, which is what makes the filtering below possible

## Retrieval with metadata filtering

```mermaid
flowchart TD
    Q["question"] --> QE["embed with all-mpnet-base-v2"]
    Q --> FQ{"any filters?<br/>source, date_from, date_to"}
    FQ -- yes --> MI["matching_ids<br/>pandas mask on the chunk metadata"]
    MI --> SEL["faiss.IDSelectorBatch"]
    SEL --> S["FAISS ranks only the allowed chunks"]
    FQ -- no --> S2["FAISS ranks all chunks"]
    QE --> S
    QE --> S2
    S --> K["top-k chunks"]
    S2 --> K
    K --> P["numbered passages<br/>with source and date"]
    P --> G["Qwen2.5-Instruct<br/>answer only from the passages"]
    G --> A["answer"]
```

`matching_ids` finds the chunks whose `source` and `date` match (dates are stored as `YYYY-MM-DD` text, so `>=` and `<=` compare them correctly), and `faiss.SearchParameters(sel=faiss.IDSelectorBatch(ids))` makes FAISS score only those chunks.

**Why filter before ranking?** The other option is to search everything and throw away the results that don't match. For "What is Bitcoin and how is it mined?" restricted to `news`:

| Method | Results |
|---|---|
| Search, then filter the top 3 | **0 of 3**: the 3 closest chunks overall were all guides |
| Filter, then search | **3 of 3**: Bitcoin passing $100,000 (twice) and the 2024 halving |

## The agent

The basic pipeline always retrieves, even for "What is 15% of 240?". The agent turns retrieval into a tool that the model decides whether to use.

```mermaid
sequenceDiagram
    participant U as User
    participant L as Agent loop
    participant Q as Qwen2.5-Instruct
    participant R as Filtered retrieve
    U->>L: question
    L->>Q: rules + question + search_knowledge_base definition
    alt no search needed
        Q-->>L: answer
    else search
        Q-->>L: tool call with query, source, date_from, date_to
        L->>R: filtered FAISS search, top 5 chunks
        R-->>L: numbered passages
        L->>Q: passages as a tool message
        Q-->>L: answer, or another search (up to 3)
    end
    L-->>U: answer + the searches it made
```

- **The tool** is described in JSON (name, description, parameters). The description tells the model what is in each source and the date range of the news. `enum` limits `source` to `guide` or `news`
- **Tool calls**: Qwen replies with a `<tool_call>{...}</tool_call>` block instead of an answer when it wants to search. `parse_tool_calls` reads the JSON, and `normalize_args` fixes small mistakes (`"News"` instead of `"news"`, dates in other formats) so a bad filter becomes no filter instead of an error
- **Safety nets**: after 3 searches the model has to answer, and if it calls a tool that doesn't exist, it is asked again without tools

## Models

| Role | Model | Notes |
|---|---|---|
| Embeddings | `sentence-transformers/all-mpnet-base-v2` | 768 dimensions, 12 layers. Compared against the reference's `all-MiniLM-L6-v2` (384 dimensions, 6 layers) |
| LLM | `Qwen/Qwen2.5-3B-Instruct` on a GPU, `Qwen2.5-1.5B-Instruct` on CPU | instruction-tuned chat model with tool calling, generating greedily so answers are repeatable |

## Results (T4 GPU, Qwen2.5-3B)

**Embedding models**: both found the FTX article for "Why did FTX go bankrupt?". For "How do I keep my crypto safe?", mpnet returned only the wallets guide while MiniLM put the stablecoins guide first. mpnet wasn't better every time: for "Why did fees on layer 2 drop?" it found the Dencun upgrade (the real answer) but ranked the unrelated halving above it, while MiniLM missed Dencun completely.

**Filtering**: every filtered search returned only matching chunks, for example `news` from 2025 returned only the GENIUS Act and Pectra articles.

**Agent decisions:**

| Question | What the agent did | |
|---|---|---|
| Hi! What can you help me with? | answered directly | ✓ |
| What is 15% of 240? | searched `guide`, then `news`, then answered 36 | ✗ shouldn't have searched |
| What is a seed phrase and why should I keep it secret? | searched `guide` | ✓ |
| What happened with crypto ETFs in 2024? | searched `news` from 2024-01-01 to 2024-12-31, covered both bitcoin and ether ETFs | ✓ |
| What does the GENIUS Act require from stablecoin issuers? | searched `news`, listed all four requirements | ✓ |
| What crypto news happened after June 2024? | searched `news` with "after June 2024" in the query but **no date filter** | ✗ listed the April 2024 halving as news after June |

**Limitations**:

- A 3B model doesn't reliably turn a time period into `date_from`/`date_to`, even with examples in the instructions. A larger model or a date check in code would fix this
- The agent's answers never cited the passages with [1] as instructed, and sometimes added details that weren't in the documents. A faithfulness check like RAGAs would catch this

## Running

1. Open `Assignment-3.ipynb` in Google Colab and pick *Runtime → Change runtime type → T4 GPU* (it also runs on CPU with the smaller model, just more slowly)
2. Upload `data/crypto/` to `Colab Notebooks/Data/crypto` in your Google Drive, or change `data_path` in the notebook
3. *Runtime → Run all*. The models download from Hugging Face the first time
