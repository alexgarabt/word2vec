// Word2Vec: Skip-gram with Negative Sampling (SGNS)
// Mikolov et al. 2013a,b — implemented from the math we derived

import type {
    WordEmbedding,
    VocabEntry,
    Word2VecConfig,
    Word2VecModel,
    TrainingEvent
} from "./types.ts";
import { cosineSimilarity } from "./math.ts";
import {
    computeSmoothedDistribution,
    buildAliasTable,
    buildIndexAliasTable,
    sampleNegatives,
    sampleNegativeIndices,
} from "./alias.ts";


const DEFAULT_CONFIG: Word2VecConfig = {
    debug: false,
    d: 100,
    L: 5,
    k: 10,
    alpha: 0.75,
    eta: 0.025,
    epochs: 5,
    minCount: 2
}
/**
 * Builds a filtered vocabulary from word counts.
 *
 * Words with count < minCount are discarded — their embeddings would be
 * unreliable anyway due to insufficient training signal.
 *
 * Returns sorted by descending count (most frequent first)
 */
function buildVocab(
    wordCounts: Map<string, number>,
    minCount: number
): { vocab: VocabEntry[]; wordToIndex: Map<string, number>; indexToWord: string[] } {

    // Filter and sort
    const vocab: VocabEntry[] = [];
    for (const [word, count] of wordCounts) {
        if (count >= minCount) {
            vocab.push({ word, count });
        }
    }
    vocab.sort((a, b) => b.count - a.count);

    // Build bidirectional mappings: word ↔ index
    const wordToIndex = new Map<string, number>();
    const indexToWord: string[] = [];
    for (let i = 0; i < vocab.length; i++) {
        wordToIndex.set(vocab[i]!.word, i);
        indexToWord.push(vocab[i]!.word);
    }

    return { vocab, wordToIndex, indexToWord };
}

/**
 * Trains Word2Vec skip-gram with negative sampling on a token sequence.
 *
 * Internally uses flat Float32Array buffers for cache-friendly memory access
 * and pre-allocated gradient buffers to minimize GC pressure.
 * The public Word2VecModel returned in the "done" event uses number[][] for
 * compatibility with the rest of the API.
 *
 * For each position t in the corpus:
 *   1. Sample dynamic window size l ~ Uniform(1, L)
 *   2. For each context position j in [t-l, t+l], j ≠ t:
 *      a. (w, c_pos) = (tokens[t], tokens[j])  → positive pair
 *      b. Sample k negatives from the alias table
 *      c. Compute gradients and update embeddings
 *
 * The learning rate decays linearly from η to near 0 over training.
 */
export function* train(
    tokens: string[],
    wordCounts: Map<string, number>,
    userConfig?: Partial<Word2VecConfig>
): Generator<TrainingEvent, void, undefined> {

    const config: Word2VecConfig = { ...DEFAULT_CONFIG, ...userConfig };
    const { d, L, k, alpha, eta, epochs, minCount, debug } = config;

    const { vocab, wordToIndex, indexToWord } = buildVocab(wordCounts, minCount);
    const vocabSize = vocab.length;

    if (vocabSize === 0) {
        throw new Error("Empty vocabulary after filtering. Lower minCount or use more text.");
    }

    // Convert corpus to index array (Int32Array for cache-friendliness)
    const corpusIndices = new Int32Array(tokens.length);
    let corpusLen = 0;
    for (const token of tokens) {
        const idx = wordToIndex.get(token);
        if (idx !== undefined) {
            corpusIndices[corpusLen++] = idx;
        }
    }

    yield {
        type: "init",
        vocabSize,
        corpusTokens: corpusLen,
        rawTokens: tokens.length,
        config,
    };

    // ── Build alias tables ──
    // String-based table for debug:pair events (needs word strings for the negatives array)
    const smoothedDist = computeSmoothedDistribution(vocab, alpha);
    const aliasTable = debug ? buildAliasTable(smoothedDist) : null;
    // Index-based table for the hot loop (avoids string allocations + Map lookups)
    const indexAliasTable = buildIndexAliasTable(smoothedDist);

    // ── Flat Float32Array embedding matrices ──
    // W[i] lives at offset i*d .. (i+1)*d in the flat buffer
    // Contiguous memory = much better cache locality than number[][]
    const W = new Float32Array(vocabSize * d);
    const C = new Float32Array(vocabSize * d); // zeros by default
    const range = 0.5 / d;
    for (let i = 0; i < vocabSize * d; i++) {
        W[i] = (Math.random() - 0.5) * 2 * range;
    }

    // ── Pre-allocated buffers (reused every pair, zero GC pressure) ──
    const wGrad = new Float32Array(d);
    const negIndices = new Int32Array(k);

    const totalPairs = corpusLen * 2 * L;
    const totalUpdates = totalPairs * epochs;
    let updateCount = 0;

    // ── Training loop ──
    for (let epoch = 0; epoch < epochs; epoch++) {
        let epochLoss = 0;
        let pairCount = 0;

        for (let t = 0; t < corpusLen; t++) {
            const wIdx = corpusIndices[t]!;
            const wOff = wIdx * d;  // offset into flat buffer
            const l = Math.floor(Math.random() * L) + 1;

            for (let j = t - l; j <= t + l; j++) {
                if (j === t || j < 0 || j >= corpusLen) continue;

                const cPosIdx = corpusIndices[j]!;
                const cPosOff = cPosIdx * d;

                const progress = updateCount / totalUpdates;
                const currentEta = Math.max(eta * (1.0 - progress), eta * 0.0001);

                // ── Inline dot product (avoids function call overhead) ──
                let dotPos = 0;
                for (let i = 0; i < d; i++) {
                    dotPos += C[cPosOff + i]! * W[wOff + i]!;
                }

                // ── Inline sigmoid with clamping ──
                const clampedPos = Math.max(-500, Math.min(500, dotPos));
                const sigPos = 1.0 / (1.0 + Math.exp(-clampedPos));

                const posLoss = -Math.log(sigPos + 1e-10);
                epochLoss += posLoss;

                const gradScalePos = sigPos - 1.0;

                // ── Zero gradient buffer (pre-allocated, no allocation) ──
                wGrad.fill(0);

                // Accumulate gradient from positive context
                for (let i = 0; i < d; i++) {
                    wGrad[i]! += gradScalePos * C[cPosOff + i]!;
                }

                // Update positive context embedding
                for (let i = 0; i < d; i++) {
                    C[cPosOff + i]! -= currentEta * gradScalePos * W[wOff + i]!;
                }

                // ── Negative sampling ──
                let pairLoss = posLoss;

                if (debug && aliasTable) {
                    // Debug path: need word strings for the event
                    const negWords = sampleNegatives(aliasTable, k, indexToWord[wIdx]);

                    for (const negWord of negWords) {
                        const cNegIdx = wordToIndex.get(negWord);
                        if (cNegIdx === undefined) continue;
                        const cNegOff = cNegIdx * d;

                        let dotNeg = 0;
                        for (let i = 0; i < d; i++) {
                            dotNeg += C[cNegOff + i]! * W[wOff + i]!;
                        }

                        const clampedNeg = Math.max(-500, Math.min(500, dotNeg));
                        const sigNeg = 1.0 / (1.0 + Math.exp(-clampedNeg));
                        const negLoss = -Math.log(1.0 - sigNeg + 1e-10);
                        epochLoss += negLoss;
                        pairLoss += negLoss;

                        for (let i = 0; i < d; i++) {
                            wGrad[i]! += sigNeg * C[cNegOff + i]!;
                        }
                        for (let i = 0; i < d; i++) {
                            C[cNegOff + i]! -= currentEta * sigNeg * W[wOff + i]!;
                        }
                    }

                    // Update target embedding
                    for (let i = 0; i < d; i++) {
                        W[wOff + i]! -= currentEta * wGrad[i]!;
                    }

                    yield {
                        type: "debug:pair",
                        target: indexToWord[wIdx]!,
                        contextPos: indexToWord[cPosIdx]!,
                        negatives: negWords,
                        dotPos,
                        sigmaPos: sigPos,
                        pairLoss,
                    };
                } else {
                    // Fast path: index-based, no string allocations
                    sampleNegativeIndices(indexAliasTable, k, wIdx, negIndices);

                    for (let n = 0; n < k; n++) {
                        const cNegOff = negIndices[n]! * d;

                        let dotNeg = 0;
                        for (let i = 0; i < d; i++) {
                            dotNeg += C[cNegOff + i]! * W[wOff + i]!;
                        }

                        const clampedNeg = Math.max(-500, Math.min(500, dotNeg));
                        const sigNeg = 1.0 / (1.0 + Math.exp(-clampedNeg));
                        const negLoss = -Math.log(1.0 - sigNeg + 1e-10);
                        epochLoss += negLoss;

                        for (let i = 0; i < d; i++) {
                            wGrad[i]! += sigNeg * C[cNegOff + i]!;
                        }
                        for (let i = 0; i < d; i++) {
                            C[cNegOff + i]! -= currentEta * sigNeg * W[wOff + i]!;
                        }
                    }

                    // Update target embedding
                    for (let i = 0; i < d; i++) {
                        W[wOff + i]! -= currentEta * wGrad[i]!;
                    }
                }

                pairCount++;
                updateCount++;
            }
        }

        const overallProgress = updateCount / totalUpdates;
        yield {
            type: "epoch",
            epoch: epoch + 1,
            totalEpochs: epochs,
            pairs: pairCount,
            avgLoss: epochLoss / Math.max(pairCount, 1),
            learningRate: Math.max(eta * (1.0 - overallProgress), eta * 0.0001),
            progress: overallProgress,
        };
    }

    // ── Convert flat buffers to number[][] for the public API ──
    const Wout: number[][] = new Array(vocabSize);
    const Cout: number[][] = new Array(vocabSize);
    for (let i = 0; i < vocabSize; i++) {
        const off = i * d;
        Wout[i] = Array.from(W.subarray(off, off + d));
        Cout[i] = Array.from(C.subarray(off, off + d));
    }

    const model: Word2VecModel = { W: Wout, C: Cout, wordToIndex, indexToWord, vocab, config };
    yield { type: "done", model };
}


export function getEmbedding(model: Word2VecModel, word: string, useSum: boolean = false): WordEmbedding | null {
    const idx = model.wordToIndex.get(word);
    if (idx === undefined) return null;
    const w = model.W[idx]!;
    if (!useSum) return [...w];
    const c = model.C[idx]!;
    return w.map((val, i) => val + c[i]!);
}

export function mostSimilar(model: Word2VecModel, word: string, topN: number = 10): { word: string; similarity: number }[] {
    const idx = model.wordToIndex.get(word);
    if (idx === undefined) return [];
    const queryVec = model.W[idx]!;
    const d = model.config.d;
    const results: { word: string; similarity: number }[] = [];
    for (let i = 0; i < model.indexToWord.length; i++) {
        if (i === idx) continue;
        results.push({
            word: model.indexToWord[i]!,
            similarity: cosineSimilarity(queryVec, model.W[i]!, d),
        });
    }
    results.sort((a, b) => b.similarity - a.similarity);
    return results.slice(0, topN);
}

export function analogy(model: Word2VecModel, a: string, b: string, aStar: string, topN: number = 5): { word: string; similarity: number }[] {
    const aIdx = model.wordToIndex.get(a);
    const bIdx = model.wordToIndex.get(b);
    const aStarIdx = model.wordToIndex.get(aStar);
    if (aIdx === undefined || bIdx === undefined || aStarIdx === undefined) return [];
    const d = model.config.d;
    const target: number[] = new Array(d);
    for (let i = 0; i < d; i++) {
        target[i] = model.W[bIdx]![i]! - model.W[aIdx]![i]! + model.W[aStarIdx]![i]!;
    }
    const excluded = new Set([aIdx, bIdx, aStarIdx]);
    const results: { word: string; similarity: number }[] = [];
    for (let i = 0; i < model.indexToWord.length; i++) {
        if (excluded.has(i)) continue;
        results.push({
            word: model.indexToWord[i]!,
            similarity: cosineSimilarity(target, model.W[i]!, d),
        });
    }
    results.sort((a, b) => b.similarity - a.similarity);
    return results.slice(0, topN);
}
