/**
 * Sigmoid (logistic) function: σ(x) = 1 / (1 + e^{-x})
 */
export function sigmoid(x: number): number {
    const clamped = Math.max(-500, Math.min(500, x));
    return 1.0 / (1.0 + Math.exp(-clamped));
}

/**
 * Dot product: a · b = Σ aᵢbᵢ
 *
 * Both vectors must have the same length d.
 */
export function dot(a: number[], b: number[], d: number): number {
    let sum = 0;
    for (let i = 0; i < d; i++) {
        sum += a[i]! * b[i]!;
    }
    return sum;
}

export function cosineSimilarity(a: number[], b: number[], d: number): number {
    let dotProduct = 0;
    let normalA = 0;
    let normalB = 0;
    for (let i = 0; i < d; i++) {
        dotProduct += a[i]! * b[i]!;
        normalA += a[i]! * a[i]!;
        normalB += b[i]! * b[i]!;
    }

    const denominator = Math.sqrt(normalA) * Math.sqrt(normalB);
    if (denominator === 0) return 0;
    return dotProduct / denominator;
}
