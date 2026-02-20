// Walker's Alias Method (1977)
// O(1) sampling from arbitrary discrete distributions

import type { VocabEntry, AliasCell, AliasTable, ScaledEntry } from "./types.ts";

/**
 * Computes P_α(w) = count(w)^α / Σ count(w')^α for each word.
 *
 * @param vocab - Array of words with their corpus frequencies
 * @param alpha - Smoothing exponent (0.75 in Word2Vec)
 * @returns Array of { word, probability } where probabilities sum to 1
 *
 * Complexity: O(|V|)
 */
export function computeSmoothedDistribution(
    vocab: readonly VocabEntry[],
    alpha: number = 0.75
): { word: string; probability: number }[] {

    // Step 1a: raise each count to the power α
    // count^0.75 flattens the distribution: rare words gain probability
    const smoothedCounts: number[] = vocab.map(
        (entry: VocabEntry): number => Math.pow(entry.count, alpha)
    );

    // Step 1b: compute the denominator (normalization constant Z)
    // Z = Σ count(w')^α
    const Z: number = smoothedCounts.reduce(
        (sum: number, val: number): number => sum + val,
        0
    );

    // Step 1c: divide each count^α by Z to obtain a probability
    return vocab.map(
        (entry: VocabEntry, i: number) => ({
            word: entry.word,
            probability: smoothedCounts[i]! / Z,
        })
    );
}

/**
 * Builds the Alias Table from a probability distribution.
 *
 * Algorithm:
 *   1. Scale all probabilities by n (number of elements)
 *   2. Partition into two lists: "small" (scaled < 1) and "large" (scaled ≥ 1)
 *   3. Pair up: take one from small and one from large.
 *      - The small becomes primary in its cell with threshold = its scaled prob
 *      - The large donates what's missing (1 - threshold) as alias
 *      - The large's scaled prob is reduced by the donated amount
 *      - If the large is now < 1, it moves to small; otherwise stays in large
 *   4. Any leftovers (due to floating-point rounding) get threshold = 1
 *
 * Complexity: O(|V|) time, O(|V|) space
 *
 * @param distribution - Array of { word, probability } summing to 1
 * @returns AliasTable ready for O(1) sampling
 */
export function buildAliasTable(
    distribution: readonly { word: string; probability: number }[]
): AliasTable {

    const n: number = distribution.length;

    //  Step 2a: Scale probabilities by n
    // Why × n? There are n cells, each chosen with probability 1/n.
    // For cell i to contribute P(word_i) to the overall sampling,
    // the fraction of cell i occupied by word_i must be P(word_i) × n.
    const scaled: ScaledEntry[] = distribution.map(
        (entry): ScaledEntry => ({
            word: entry.word,
            scaledProb: entry.probability * n,
        })
    );

    // Step 2b: Partition into small and large
    // We use arrays as stacks (push/pop) for O(1) per operation
    const small: number[] = [];  // indices of words with scaled prob < 1
    const large: number[] = [];  // indices of words with scaled prob ≥ 1

    // Mutable array to track remaining scaled probs as "large" words donate
    const probs: number[] = scaled.map((s: ScaledEntry): number => s.scaledProb);

    for (let i = 0; i < n; i++) {
        if (probs[i]! < 1.0) {
            small.push(i);
        } else {
            large.push(i);
        }
    }

    const cells: AliasCell[] = new Array(n);

    // --- Step 2d: Pair small with large ---
    while (small.length > 0 && large.length > 0) {
        const s: number = small.pop()!;
        const l: number = large.pop()!;

        // Create cell: primary is the small, alias is the large
        cells[s] = {
            primary: scaled[s]!.word,
            alias: scaled[l]!.word,
            threshold: probs[s]!,  // fraction of cell occupied by primary
        };

        // The large donates what was needed to fill the small's cell
        probs[l] = probs[l]! - (1.0 - probs[s]!);

        // Is the large still large after donating?
        if (probs[l] < 1.0) {
            small.push(l);
        } else {
            large.push(l);
        }
    }

    // --- Step 2e: Handle leftovers (floating-point rounding errors) ---
    while (large.length > 0) {
        const l: number = large.pop()!;
        cells[l] = {
            primary: scaled[l]!.word,
            alias: scaled[l]!.word,   // alias = itself (always picks primary)
            threshold: 1.0,
        };
    }

    while (small.length > 0) {
        const s: number = small.pop()!;
        cells[s] = {
            primary: scaled[s]!.word,
            alias: scaled[s]!.word,
            threshold: 1.0,
        };
    }

    return { cells, size: n };
}

/**
 * Samples a word from the distribution in O(1).
 *
 * Algorithm:
 *   1. Pick a cell uniformly at random: i ~ Uniform{0, 1, ..., n-1}
 *   2. Generate a random number: u ~ Uniform(0, 1)
 *   3. If u < threshold[i] → return primary[i]
 *      If u ≥ threshold[i] → return alias[i]
 *
 * @param table - Previously built AliasTable
 * @returns The sampled word
 *
 * Complexity: O(1) — exactly 2 random numbers, 1 comparison, 1 lookup
 */
export function sample(table: AliasTable): string {
    const cellIndex: number = Math.floor(Math.random() * table.size);
    const u: number = Math.random();
    const cell: AliasCell = table.cells[cellIndex]!;
    return u < cell.threshold ? cell.primary : cell.alias;
}

/**
 * Samples k words
 * Optionally excludes a word (the target w).
 */
export function sampleNegatives(
    table: AliasTable,
    k: number,
    exclude?: string
): string[] {
    const negatives: string[] = [];

    while (negatives.length < k) {
        const word: string = sample(table);
        if (word !== exclude) {
            negatives.push(word);
        }
    }

    return negatives;
}

// ── Index-based alias table (avoids string lookups in the training hot loop) ──

export interface IndexAliasTable {
    readonly primary: Int32Array;   // primary index per cell
    readonly alias: Int32Array;     // alias index per cell
    readonly threshold: Float32Array;
    readonly size: number;
}

/**
 * Builds an alias table that operates on vocab indices instead of strings.
 * Used internally by the optimized training loop.
 */
export function buildIndexAliasTable(
    distribution: readonly { probability: number }[]
): IndexAliasTable {
    const n = distribution.length;
    const primary = new Int32Array(n);
    const aliasArr = new Int32Array(n);
    const threshold = new Float32Array(n);
    const probs = new Float64Array(n);

    for (let i = 0; i < n; i++) {
        probs[i] = distribution[i]!.probability * n;
    }

    const small: number[] = [];
    const large: number[] = [];

    for (let i = 0; i < n; i++) {
        if (probs[i]! < 1.0) small.push(i);
        else large.push(i);
    }

    while (small.length > 0 && large.length > 0) {
        const s = small.pop()!;
        const l = large.pop()!;
        primary[s] = s;
        aliasArr[s] = l;
        threshold[s] = probs[s]!;
        probs[l] = probs[l]! - (1.0 - probs[s]!);
        if (probs[l]! < 1.0) small.push(l);
        else large.push(l);
    }

    while (large.length > 0) {
        const l = large.pop()!;
        primary[l] = l;
        aliasArr[l] = l;
        threshold[l] = 1.0;
    }

    while (small.length > 0) {
        const s = small.pop()!;
        primary[s] = s;
        aliasArr[s] = s;
        threshold[s] = 1.0;
    }

    return { primary, alias: aliasArr, threshold, size: n };
}

/** O(1) sample returning a vocab index. */
export function sampleIndex(table: IndexAliasTable): number {
    const i = Math.floor(Math.random() * table.size);
    return Math.random() < table.threshold[i]! ? table.primary[i]! : table.alias[i]!;
}

/**
 * Samples k negative vocab indices, excluding one index.
 * Pre-allocated output buffer to avoid allocations in the hot loop.
 */
export function sampleNegativeIndices(
    table: IndexAliasTable,
    k: number,
    exclude: number,
    out: Int32Array,
): number {
    let count = 0;
    while (count < k) {
        const idx = sampleIndex(table);
        if (idx !== exclude) {
            out[count] = idx;
            count++;
        }
    }
    return count;
}
