import { describe, it, expect } from "vitest";
import { sigmoid, dot, cosineSimilarity } from "../math.ts";

describe("sigmoid", () => {
    it("returns 0.5 for input 0", () => {
        expect(sigmoid(0)).toBeCloseTo(0.5);
    });

    it("approaches 1 for large positive input", () => {
        expect(sigmoid(10)).toBeCloseTo(1, 4);
    });

    it("approaches 0 for large negative input", () => {
        expect(sigmoid(-10)).toBeCloseTo(0, 4);
    });

    it("handles extreme values without overflow", () => {
        expect(sigmoid(1000)).toBeCloseTo(1);
        expect(sigmoid(-1000)).toBeCloseTo(0);
        expect(Number.isFinite(sigmoid(1e10))).toBe(true);
        expect(Number.isFinite(sigmoid(-1e10))).toBe(true);
    });
});

describe("dot", () => {
    it("computes dot product correctly", () => {
        expect(dot([1, 2, 3], [4, 5, 6], 3)).toBe(32);
    });

    it("returns 0 for orthogonal vectors", () => {
        expect(dot([1, 0], [0, 1], 2)).toBe(0);
    });

    it("handles zero vectors", () => {
        expect(dot([0, 0, 0], [1, 2, 3], 3)).toBe(0);
    });
});

describe("cosineSimilarity", () => {
    it("returns 1 for identical vectors", () => {
        expect(cosineSimilarity([1, 2, 3], [1, 2, 3], 3)).toBeCloseTo(1);
    });

    it("returns -1 for opposite vectors", () => {
        expect(cosineSimilarity([1, 0], [-1, 0], 2)).toBeCloseTo(-1);
    });

    it("returns 0 for orthogonal vectors", () => {
        expect(cosineSimilarity([1, 0], [0, 1], 2)).toBeCloseTo(0);
    });

    it("returns 0 for zero vectors", () => {
        expect(cosineSimilarity([0, 0], [1, 2], 2)).toBe(0);
    });

    it("is scale-invariant", () => {
        const a = cosineSimilarity([1, 2, 3], [4, 5, 6], 3);
        const b = cosineSimilarity([10, 20, 30], [4, 5, 6], 3);
        expect(a).toBeCloseTo(b);
    });
});
