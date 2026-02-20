import { describe, it, expect } from "vitest";
import { pcaProject2D } from "../projection.ts";

describe("pcaProject2D", () => {
    it("returns empty array for empty input", () => {
        expect(pcaProject2D([])).toEqual([]);
    });

    it("returns correct number of 2D points", () => {
        const embeddings = [
            [1, 0, 0],
            [0, 1, 0],
            [0, 0, 1],
            [1, 1, 0],
            [1, 0, 1],
        ];
        const result = pcaProject2D(embeddings);
        expect(result.length).toBe(5);
        for (const [x, y] of result) {
            expect(typeof x).toBe("number");
            expect(typeof y).toBe("number");
            expect(Number.isFinite(x)).toBe(true);
            expect(Number.isFinite(y)).toBe(true);
        }
    });

    it("preserves relative distances (data along one axis)", () => {
        // Points along a line in 3D should project close to a line in 2D
        const embeddings = Array.from({ length: 10 }, (_, i) => [i, 0, 0]);
        const result = pcaProject2D(embeddings);

        // Check that points are ordered along the first PC
        const xCoords = result.map(([x]) => x);
        // Should be monotonically increasing or decreasing
        const diffs = xCoords.slice(1).map((x, i) => x - xCoords[i]!);
        const allPositive = diffs.every((d) => d > 0);
        const allNegative = diffs.every((d) => d < 0);
        expect(allPositive || allNegative).toBe(true);
    });

    it("handles high-dimensional data", () => {
        const d = 100;
        const n = 50;
        const embeddings = Array.from({ length: n }, () =>
            Array.from({ length: d }, () => Math.random() - 0.5),
        );
        const result = pcaProject2D(embeddings);
        expect(result.length).toBe(n);
    });
});
