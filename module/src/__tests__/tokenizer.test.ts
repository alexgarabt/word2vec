import { describe, it, expect } from "vitest";
import { tokenize, countWords } from "../tokenizer.ts";

describe("tokenize", () => {
    it("lowercases and splits on whitespace", () => {
        expect(tokenize("Hello World")).toEqual(["hello", "world"]);
    });

    it("removes punctuation", () => {
        expect(tokenize("Hello, world! How's it?")).toEqual(["hello", "world", "how", "it"]);
    });

    it("filters single-character tokens", () => {
        expect(tokenize("I am a cat")).toEqual(["am", "cat"]);
    });

    it("handles multiple spaces", () => {
        expect(tokenize("  hello   world  ")).toEqual(["hello", "world"]);
    });

    it("returns empty for empty input", () => {
        expect(tokenize("")).toEqual([]);
    });
});

describe("countWords", () => {
    it("counts word frequencies", () => {
        const counts = countWords(["the", "cat", "the", "dog", "the"]);
        expect(counts.get("the")).toBe(3);
        expect(counts.get("cat")).toBe(1);
        expect(counts.get("dog")).toBe(1);
    });

    it("returns empty map for empty input", () => {
        expect(countWords([]).size).toBe(0);
    });
});
