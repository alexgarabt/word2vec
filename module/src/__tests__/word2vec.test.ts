import { describe, it, expect } from "vitest";
import { tokenize, countWords } from "../tokenizer.ts";
import { train, mostSimilar } from "../word2vec.ts";

describe("train", () => {
    const sentences = [
        "the king rules the kingdom with power and wisdom",
        "the queen rules the kingdom with grace and wisdom",
        "the man works in the field every day",
        "the woman works in the garden every day",
    ];
    const corpus = Array(50).fill(sentences.join(" ")).join(" ");
    const tokens = tokenize(corpus);
    const wordCounts = countWords(tokens);

    it("yields init, epoch, and done events", () => {
        const gen = train(tokens, wordCounts, { epochs: 2, d: 20, debug: false });
        const events: string[] = [];
        for (const event of gen) {
            events.push(event.type);
        }
        expect(events[0]).toBe("init");
        expect(events.filter((e) => e === "epoch").length).toBe(2);
        expect(events[events.length - 1]).toBe("done");
    });

    it("loss decreases over training", () => {
        const gen = train(tokens, wordCounts, { epochs: 10, d: 30, debug: false });
        const losses: number[] = [];
        for (const event of gen) {
            if (event.type === "epoch") losses.push(event.avgLoss);
        }
        // First loss should be higher than last loss
        expect(losses[0]).toBeGreaterThan(losses[losses.length - 1]!);
    });

    it("mostSimilar returns results with positive similarity", () => {
        const gen = train(tokens, wordCounts, { epochs: 20, d: 50, debug: false });
        let model;
        for (const event of gen) {
            if (event.type === "done") model = event.model;
        }
        expect(model).toBeDefined();
        const results = mostSimilar(model!, "king", 10);
        expect(results.length).toBe(10);
        // All similarity scores should be finite
        expect(results.every((r) => Number.isFinite(r.similarity))).toBe(true);
        // Top result should have positive similarity
        expect(results[0]!.similarity).toBeGreaterThan(0);
    });

    it("yields debug:pair events when debug is true", () => {
        const gen = train(tokens, wordCounts, { epochs: 1, d: 10, debug: true });
        let pairCount = 0;
        for (const event of gen) {
            if (event.type === "debug:pair") pairCount++;
        }
        expect(pairCount).toBeGreaterThan(0);
    });
});
