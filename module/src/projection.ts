/**
 * 2D projection methods for embedding visualization.
 *
 * PCA: fast, deterministic, preserves global structure
 * t-SNE: slower, stochastic, preserves local neighborhoods
 */

/**
 * Projects high-dimensional embeddings to 2D using PCA.
 *
 * Algorithm:
 *   1. Center data (subtract mean)
 *   2. Compute d×d covariance matrix
 *   3. Power iteration for top-2 eigenvectors
 *   4. Project each embedding → (x, y)
 *
 * O(|V| × d²) — typically <100ms for reasonable vocabs.
 */
export function pcaProject2D(embeddings: number[][]): [number, number][] {
    const n = embeddings.length;
    if (n === 0) return [];
    const d = embeddings[0]!.length;

    // 1. Center the data
    const mean = new Float64Array(d);
    for (let i = 0; i < n; i++) {
        const row = embeddings[i]!;
        for (let j = 0; j < d; j++) {
            mean[j]! += row[j]!;
        }
    }
    for (let j = 0; j < d; j++) {
        mean[j]! /= n;
    }

    const centered: Float64Array[] = new Array(n);
    for (let i = 0; i < n; i++) {
        const row = embeddings[i]!;
        const c = new Float64Array(d);
        for (let j = 0; j < d; j++) {
            c[j] = row[j]! - mean[j]!;
        }
        centered[i] = c;
    }

    // 2. Compute covariance matrix (d × d)
    const cov = new Float64Array(d * d);
    for (let i = 0; i < n; i++) {
        const row = centered[i]!;
        for (let a = 0; a < d; a++) {
            for (let b = a; b < d; b++) {
                const val = row[a]! * row[b]!;
                cov[a * d + b]! += val;
                if (a !== b) cov[b * d + a]! += val;
            }
        }
    }
    for (let i = 0; i < d * d; i++) {
        cov[i]! /= n - 1;
    }

    // 3. Power iteration for top-2 eigenvectors
    const pc1 = powerIteration(cov, d, 200);
    // Deflate: remove first component from covariance
    const deflated = new Float64Array(cov);
    const lambda1 = vecDot(matVecMul(cov, pc1, d), pc1, d);
    for (let a = 0; a < d; a++) {
        for (let b = 0; b < d; b++) {
            deflated[a * d + b]! -= lambda1 * pc1[a]! * pc1[b]!;
        }
    }
    const pc2 = powerIteration(deflated, d, 200);

    // 4. Project each centered embedding onto the two principal components
    const result: [number, number][] = new Array(n);
    for (let i = 0; i < n; i++) {
        const row = centered[i]!;
        result[i] = [vecDot(row, pc1, d), vecDot(row, pc2, d)];
    }
    return result;
}

/** Power iteration to find the dominant eigenvector of a d×d matrix. */
function powerIteration(
    matrix: Float64Array,
    d: number,
    maxIter: number,
): Float64Array {
    const v = new Float64Array(d);
    for (let i = 0; i < d; i++) {
        v[i] = Math.random() - 0.5;
    }
    normalize(v, d);

    for (let iter = 0; iter < maxIter; iter++) {
        const Av = matVecMul(matrix, v, d);
        normalize(Av, d);

        const convergence = Math.abs(vecDot(v, Av, d));
        for (let i = 0; i < d; i++) v[i] = Av[i]!;
        if (convergence > 1 - 1e-10) break;
    }

    return v;
}

function matVecMul(
    matrix: Float64Array,
    vec: Float64Array,
    d: number,
): Float64Array {
    const result = new Float64Array(d);
    for (let i = 0; i < d; i++) {
        let sum = 0;
        for (let j = 0; j < d; j++) {
            sum += matrix[i * d + j]! * vec[j]!;
        }
        result[i] = sum;
    }
    return result;
}

function vecDot(a: Float64Array, b: Float64Array, d: number): number {
    let sum = 0;
    for (let i = 0; i < d; i++) {
        sum += a[i]! * b[i]!;
    }
    return sum;
}

function normalize(v: Float64Array, d: number): void {
    let norm = 0;
    for (let i = 0; i < d; i++) norm += v[i]! * v[i]!;
    norm = Math.sqrt(norm);
    if (norm > 0) {
        for (let i = 0; i < d; i++) v[i]! /= norm;
    }
}

/**
 * t-SNE projection to 2D.
 *
 * Based on van der Maaten & Hinton (2008), simplified implementation.
 *
 * @param embeddings - Array of d-dimensional vectors
 * @param perplexity - Controls neighborhood size (default 30)
 * @param iterations - Number of optimization steps (default 500)
 * @param learningRate - Gradient descent step size (default 10)
 */
export function tsneProject2D(
    embeddings: number[][],
    perplexity = 30,
    iterations = 500,
    learningRate = 10,
): [number, number][] {
    const n = embeddings.length;
    if (n === 0) return [];
    const d = embeddings[0]!.length;

    // Compute pairwise distances
    const dist = new Float64Array(n * n);
    for (let i = 0; i < n; i++) {
        for (let j = i + 1; j < n; j++) {
            let sum = 0;
            for (let k = 0; k < d; k++) {
                const diff = embeddings[i]![k]! - embeddings[j]![k]!;
                sum += diff * diff;
            }
            dist[i * n + j] = sum;
            dist[j * n + i] = sum;
        }
    }

    // Compute P (symmetric affinities)
    const P = computeAffinities(dist, n, perplexity);

    // Initialize Y randomly
    const Y: Float64Array[] = new Array(n);
    for (let i = 0; i < n; i++) {
        Y[i] = new Float64Array([
            (Math.random() - 0.5) * 0.01,
            (Math.random() - 0.5) * 0.01,
        ]);
    }

    const gains = new Float64Array(n * 2).fill(1);
    const yMomentum: Float64Array[] = new Array(n);
    for (let i = 0; i < n; i++) {
        yMomentum[i] = new Float64Array(2);
    }

    for (let iter = 0; iter < iterations; iter++) {
        const { Q, qDenom } = computeLowDimAffinities(Y, n);
        const momentum = iter < 250 ? 0.5 : 0.8;
        const exaggeration = iter < 100 ? 4.0 : 1.0;

        for (let i = 0; i < n; i++) {
            const yi = Y[i]!;
            const mi = yMomentum[i]!;
            const gradX = computeGradient(i, 0, P, Q, Y, n, qDenom, exaggeration);
            const gradY = computeGradient(i, 1, P, Q, Y, n, qDenom, exaggeration);

            const gix = i * 2;
            const giy = i * 2 + 1;

            gains[gix] = (Math.sign(gradX) !== Math.sign(mi[0]!))
                ? gains[gix]! + 0.2
                : Math.max(gains[gix]! * 0.8, 0.01);
            gains[giy] = (Math.sign(gradY) !== Math.sign(mi[1]!))
                ? gains[giy]! + 0.2
                : Math.max(gains[giy]! * 0.8, 0.01);

            mi[0] = momentum * mi[0]! - learningRate * gains[gix]! * gradX;
            mi[1] = momentum * mi[1]! - learningRate * gains[giy]! * gradY;

            yi[0] = yi[0]! + mi[0]!;
            yi[1] = yi[1]! + mi[1]!;
        }

        // Re-center
        let meanX = 0, meanY = 0;
        for (let i = 0; i < n; i++) {
            meanX += Y[i]![0]!;
            meanY += Y[i]![1]!;
        }
        meanX /= n;
        meanY /= n;
        for (let i = 0; i < n; i++) {
            const yi = Y[i]!;
            yi[0] = yi[0]! - meanX;
            yi[1] = yi[1]! - meanY;
        }
    }

    const result: [number, number][] = new Array(n);
    for (let i = 0; i < n; i++) {
        result[i] = [Y[i]![0]!, Y[i]![1]!];
    }
    return result;
}

function computeAffinities(
    dist: Float64Array,
    n: number,
    perplexity: number,
): Float64Array {
    const P = new Float64Array(n * n);
    const targetEntropy = Math.log(perplexity);

    for (let i = 0; i < n; i++) {
        let lo = 1e-10;
        let hi = 1e4;
        let sigma = 1;

        for (let attempt = 0; attempt < 50; attempt++) {
            sigma = (lo + hi) / 2;
            const beta = 1 / (2 * sigma * sigma);

            let sumP = 0;
            for (let j = 0; j < n; j++) {
                if (j === i) continue;
                sumP += Math.exp(-beta * dist[i * n + j]!);
            }

            let entropy = 0;
            for (let j = 0; j < n; j++) {
                if (j === i) continue;
                const p = Math.exp(-beta * dist[i * n + j]!) / sumP;
                if (p > 1e-10) entropy -= p * Math.log(p);
            }

            if (entropy > targetEntropy) {
                hi = sigma;
            } else {
                lo = sigma;
            }

            if (Math.abs(entropy - targetEntropy) < 1e-5) break;
        }

        const beta = 1 / (2 * sigma * sigma);
        let sumP = 0;
        for (let j = 0; j < n; j++) {
            if (j === i) continue;
            sumP += Math.exp(-beta * dist[i * n + j]!);
        }
        for (let j = 0; j < n; j++) {
            if (j === i) continue;
            P[i * n + j] = Math.exp(-beta * dist[i * n + j]!) / sumP;
        }
    }

    // Symmetrize: P_ij = (P_i|j + P_j|i) / (2n)
    const symP = new Float64Array(n * n);
    for (let i = 0; i < n; i++) {
        for (let j = i + 1; j < n; j++) {
            const val = (P[i * n + j]! + P[j * n + i]!) / (2 * n);
            symP[i * n + j] = val;
            symP[j * n + i] = val;
        }
    }

    return symP;
}

function computeLowDimAffinities(
    Y: Float64Array[],
    n: number,
): { Q: Float64Array; qDenom: number } {
    const Q = new Float64Array(n * n);
    let qDenom = 0;

    for (let i = 0; i < n; i++) {
        for (let j = i + 1; j < n; j++) {
            const dx = Y[i]![0]! - Y[j]![0]!;
            const dy = Y[i]![1]! - Y[j]![1]!;
            const val = 1 / (1 + dx * dx + dy * dy);
            Q[i * n + j] = val;
            Q[j * n + i] = val;
            qDenom += 2 * val;
        }
    }

    return { Q, qDenom };
}

function computeGradient(
    i: number,
    dim: number,
    P: Float64Array,
    Q: Float64Array,
    Y: Float64Array[],
    n: number,
    qDenom: number,
    exaggeration: number,
): number {
    let grad = 0;
    for (let j = 0; j < n; j++) {
        if (j === i) continue;
        const pij = exaggeration * P[i * n + j]!;
        const qij = Q[i * n + j]! / qDenom;
        const yDiff = Y[i]![dim]! - Y[j]![dim]!;
        grad += 4 * (pij - qij) * Q[i * n + j]! * yDiff;
    }
    return grad;
}
