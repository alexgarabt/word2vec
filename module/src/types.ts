
export type WordEmbedding = number[];

export interface Word {
    embedding: WordEmbedding;
    word: string;
}

export interface VocabEntry {
    readonly word: string;
    readonly count: number;
}

/**
 * Alias table cell
 *
 *   |  alias   |  ← up (1 - threshold)
 *   |----------|
 *   | primary  |  ← down (threshold)
 *   +----------+
 */
export interface AliasCell {
    readonly primary: string;
    readonly alias: string;
    readonly threshold: number;
}

/**
 * Complete table list to sample from
 */
export interface AliasTable {
    readonly cells: readonly AliasCell[];
    readonly size: number; // |V| = N
}

/**
 * Intermediate result
 */
export interface ScaledEntry {
    readonly word: string;
    readonly scaledProb: number; // P_alpha(word) * n
}

/**
 * Hyperparameters for skip-gram with negative sampling.
 *
 *   d  — embedding dimension           
 *   L  — max context window half-size  
 *   k  — negative samples per positive 
 *   α  — smoothing exponent for P_α    
 *   η  — initial learning rate          
 *   epochs     — full passes over the corpus           
 *   minCount   — discard words with count < minCount   
 */
export interface Word2VecConfig {
    readonly debug: boolean;
    readonly d: number;
    readonly L: number;
    readonly k: number;
    readonly alpha: number;
    readonly eta: number;
    readonly epochs: number;
    readonly minCount: number;
}

/**
 * The trained model: two embedding matrices + the word ↔ index mappings.
 *
 *   W[i]  — target embedding for word at index i    (|V| × d)
 *   C[i]  — context embedding for word at index i   (|V| × d)
 *   wordToIndex — "apricot" → 42
 *   indexToWord — 42 → "apricot"
 *   vocab — full vocabulary entries with counts
 */
export interface Word2VecModel {
    readonly W: number[][];          // target embeddings  |V| × d
    readonly C: number[][];          // context embeddings |V| × d
    readonly wordToIndex: Map<string, number>;
    readonly indexToWord: string[];
    readonly vocab: VocabEntry[];
    readonly config: Word2VecConfig;
}

/**
 * Discriminated union for all events the training generator can yield.
 * The consumer decides what to display/log based on `type`.
 *
 * Level hierarchy:
 *   - init       always yielded (once, at start)
 *   - epoch      always yielded (per-epoch summary)
 *   - debug:pair only when config.debug === true (per positive pair)
 *   - done       always yielded (once, carries final model)
 */
export type TrainingEvent =
    | TrainingEventInit
    | TrainingEventEpoch
    | TrainingEventPairDebug
    | TrainingEventDone;

/** Emitted once at the start with corpus/vocab stats */
export interface TrainingEventInit {
    readonly type: "init";
    readonly vocabSize: number;
    readonly corpusTokens: number;
    readonly rawTokens: number;
    readonly config: Word2VecConfig;
}

/** Emitted at the end of each epoch */
export interface TrainingEventEpoch {
    readonly type: "epoch";
    readonly epoch: number;        // 1-indexed
    readonly totalEpochs: number;
    readonly pairs: number;
    readonly avgLoss: number;
    readonly learningRate: number;
    readonly progress: number;     // 0..1 overall training progress
}

/**
 * Emitted per positive pair when debug=true.
 * Warning: fires thousands of times per epoch.
 */
export interface TrainingEventPairDebug {
    readonly type: "debug:pair";
    readonly target: string;
    readonly contextPos: string;
    readonly negatives: string[];
    readonly dotPos: number;
    readonly sigmaPos: number;
    readonly pairLoss: number;
}

/** Emitted once when training completes */
export interface TrainingEventDone {
    readonly type: "done";
    readonly model: Word2VecModel;
}
