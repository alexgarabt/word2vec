import { describe, it, expect } from "vitest";
import {
    computeSmoothedDistribution,
    buildAliasTable,
    sample,
    sampleNegatives,
} from "../alias.ts";

describe("computeSmoothedDistribution", () => {
    it("returns probabilities that sum to 1", () => {
        const vocab = [
            { word: "the", count: 100 },
            { word: "cat", count: 10 },
            { word: "dog", count: 5 },
        ];
        const dist = computeSmoothedDistribution(vocab, 0.75);
        const sum = dist.reduce((acc, d) => acc + d.probability, 0);
        expect(sum).toBeCloseTo(1);
    });

    it("smoothing raises rare word probabilities", () => {
        const vocab = [
            { word: "the", count: 1000 },
            { word: "rare", count: 1 },
        ];
        const dist = computeSmoothedDistribution(vocab, 0.75);
        // Without smoothing rare/the = 1/1000 = 0.001
        // With smoothing it should be much higher
        const rareProb = dist.find((d) => d.word === "rare")!.probability;
        expect(rareProb).toBeGreaterThan(0.001);
    });
});

describe("buildAliasTable + sample", () => {
    it("samples words proportional to distribution", () => {
        const dist = [
            { word: "a", probability: 0.7 },
            { word: "b", probability: 0.2 },
            { word: "c", probability: 0.1 },
        ];
        const table = buildAliasTable(dist);
        expect(table.size).toBe(3);

        const counts = new Map<string, number>();
        const N = 10000;
        for (let i = 0; i < N; i++) {
            const w = sample(table);
            counts.set(w, (counts.get(w) ?? 0) + 1);
        }

        // Check proportions (within tolerance)
        expect(counts.get("a")! / N).toBeCloseTo(0.7, 1);
        expect(counts.get("b")! / N).toBeCloseTo(0.2, 1);
        expect(counts.get("c")! / N).toBeCloseTo(0.1, 1);
    });
});

describe("sampleNegatives", () => {
    it("returns k samples", () => {
        const dist = [
            { word: "a", probability: 0.5 },
            { word: "b", probability: 0.5 },
        ];
        const table = buildAliasTable(dist);
        const negs = sampleNegatives(table, 5, "other");
        expect(negs.length).toBe(5);
    });

    it("excludes the specified word", () => {
        const dist = [
            { word: "a", probability: 0.5 },
            { word: "b", probability: 0.5 },
        ];
        const table = buildAliasTable(dist);
        const negs = sampleNegatives(table, 20, "a");
        expect(negs.every((w) => w !== "a")).toBe(true);
    });
});
