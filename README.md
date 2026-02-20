# Word2Vec Explorer

A from-scratch TypeScript implementation of **Word2Vec Skip-Gram with Negative Sampling** (Mikolov et al. 2013) 

## What is Word2Vec?

Word2Vec learns a dense vector (embedding) for every word in a corpus so that words used in similar contexts end up close together in vector space.

The **skip-gram** variant works like this: for every word in the text, look at the surrounding words (the "context window") and train a model to predict those neighbors. Instead of a full softmax over the entire vocabulary (expensive), we use **negative sampling** — for each real (word, context) pair, we sample `k` random "negative" words and train the model to distinguish the real pair from the fake ones.

After training, the weight matrix `W` contains the learned embeddings. Words like "king" and "queen" will have similar vectors, and you can even do vector arithmetic: `king - man + woman ≈ queen`.

### How this implementation works

1. **Tokenize** the input text into lowercase words, removing punctuation and single-character tokens.
2. **Build vocabulary** — count every word, discard those below `minCount`, sort by frequency.
3. **Build an alias table** (Walker 1977) over the smoothed unigram distribution `P(w)^0.75` for O(1) negative sampling.
4. **Initialize embeddings** — target matrix `W` with small random values, context matrix `C` with zeros.
5. **Train** — for each word in the corpus, sample a random window size `l ∈ [1, L]`, then for each context word in that window:
   - Compute sigmoid of the dot product between the word and context vectors.
   - Sample `k` negatives from the alias table.
   - Compute gradients and update both matrices via SGD with linear learning rate decay.
6. The training loop is a **generator** — it `yield`s events (`init`, `epoch`, `debug:pair`, `done`) so the consumer can stream progress in real time.

## UI Features

The UI is a single-page React app with two pages. The **Train** page lets you drop a text file (or paste text directly), configure all hyperparameters with sliders and presets (Quick/Standard/Deep), and start training in a Web Worker so the UI stays responsive. During training you see a live loss chart, progress stats, and a real-time feed of individual (target, context, negatives) pairs with their dot products and loss values. The **Explore** page appears after training and shows a canvas-based 2D scatter plot of all word embeddings projected via PCA (instant) or t-SNE (toggle), with zoom, pan, and hover labels. A sidebar provides similarity search with autocomplete and bar-chart scores, an analogy solver (A:B::A*:???), a word inspector showing the raw embedding as a color heatmap plus nearest neighbors, and a sortable/filterable vocabulary table.

## Getting Started

```bash
# Prerequisites: Node.js 18+ and pnpm
pnpm install
pnpm dev          # starts the UI at http://localhost:5173
pnpm test         # runs all module unit tests
pnpm typecheck    # typechecks both module and ui
```

## Project Structure

```
word2vec/
├── module/              @word2vec/module — core library, zero dependencies
│   └── src/
│       ├── word2vec.ts    training loop (generator), mostSimilar, analogy
│       ├── math.ts        sigmoid, dot, cosineSimilarity
│       ├── tokenizer.ts   tokenize, countWords
│       ├── alias.ts       Walker's alias method for O(1) sampling
│       ├── projection.ts  PCA and t-SNE for 2D visualization
│       ├── types.ts       all type definitions
│       └── __tests__/     32 unit tests (vitest)
└── ui/                  @word2vec/ui — Vite + React 19 + Tailwind v4
    └── src/
        ├── workers/       Web Worker for off-thread training
        ├── hooks/         useTraining (state machine via useReducer)
        ├── pages/         TrainPage, ExplorePage
        └── components/    FileUpload, ConfigPanel, LossChart, EmbeddingMap, etc.
```

## Module API

Install (within the monorepo the UI already depends on it via `workspace:*`):

```ts
import {
  tokenize, countWords,
  train, mostSimilar, analogy, getEmbedding,
  pcaProject2D, tsneProject2D,
} from "@word2vec/module";
```

### Training

```ts
const tokens = tokenize("the king rules the kingdom ...");
const wordCounts = countWords(tokens);

// train() is a generator — iterate to drive training
const gen = train(tokens, wordCounts, {
  d: 100,       // embedding dimensions
  L: 5,         // context window half-size
  k: 10,        // negative samples per positive pair
  eta: 0.025,   // initial learning rate
  epochs: 5,    // full passes over the corpus
  minCount: 2,  // discard words with count below this
  debug: true,  // yield per-pair debug events
});

let model;
for (const event of gen) {
  if (event.type === "init")  console.log(`Vocab: ${event.vocabSize}`);
  if (event.type === "epoch") console.log(`Epoch ${event.epoch} — loss: ${event.avgLoss.toFixed(4)}`);
  if (event.type === "done")  model = event.model;
}
```

### Querying

```ts
// Top 10 most similar words
mostSimilar(model, "king", 10);
// → [{ word: "queen", similarity: 0.69 }, ...]

// Analogy: king is to queen as man is to ???
analogy(model, "king", "queen", "man", 5);
// → [{ word: "woman", similarity: 0.58 }, ...]

// Raw embedding vector
getEmbedding(model, "king");
// → number[100]

// Sum of target + context embeddings (sometimes better)
getEmbedding(model, "king", true);
```

### 2D Projection

```ts
// PCA — fast, deterministic
const points: [number, number][] = pcaProject2D(model.W);

// t-SNE — slower, better local structure
const tsnePoints = tsneProject2D(model.W, 30, 500, 10);
//                                        perplexity, iterations, learningRate
```

### Config Defaults

| Parameter  | Default | Description                         |
|------------|---------|-------------------------------------|
| `d`        | 100     | Embedding dimensions                |
| `L`        | 5       | Max context window half-size        |
| `k`        | 10      | Negative samples per positive pair  |
| `alpha`    | 0.75    | Smoothing exponent for P_alpha      |
| `eta`      | 0.025   | Initial learning rate               |
| `epochs`   | 5       | Full passes over the corpus         |
| `minCount` | 2       | Min word frequency to keep          |
| `debug`    | false   | Emit per-pair debug events          |

## References

- Mikolov et al. — [Efficient Estimation of Word Representations in Vector Space](https://arxiv.org/abs/1301.3781) (2013)
- Mikolov et al. — [Distributed Representations of Words and Phrases and their Compositionality](https://arxiv.org/abs/1310.4546) (2013)
- Goldberg & Levy — [word2vec Explained](https://arxiv.org/abs/1402.3722) (2014)
- Walker — [An Efficient Method for Generating Discrete Random Variables with General Distributions](https://doi.org/10.1145/355744.355749) (1977)
- van der Maaten & Hinton — [Visualizing Data using t-SNE](https://www.jmlr.org/papers/v9/vandermaaten08a.html) (2008)
