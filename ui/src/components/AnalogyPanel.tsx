import { useState, useMemo, useCallback } from "react";
import type { Word2VecModel } from "@word2vec/module";
import { analogy } from "@word2vec/module";

interface AnalogyPanelProps {
    model: Word2VecModel;
    onSelectWord: (word: string) => void;
}

function WordInput({
    label,
    value,
    onChange,
    vocabulary,
}: {
    label: string;
    value: string;
    onChange: (v: string) => void;
    vocabulary: string[];
}) {
    const [focused, setFocused] = useState(false);
    const suggestions = useMemo(() => {
        if (value.length < 1 || !focused) return [];
        const lower = value.toLowerCase();
        return vocabulary.filter((w) => w.startsWith(lower)).slice(0, 5);
    }, [value, vocabulary, focused]);

    return (
        <div className="relative">
            <label className="text-xs text-muted-foreground">{label}</label>
            <input
                type="text"
                value={value}
                onChange={(e) => onChange(e.target.value)}
                onFocus={() => setFocused(true)}
                onBlur={() => setTimeout(() => setFocused(false), 150)}
                className="w-full px-3 py-1.5 bg-zinc-900 border border-border rounded-md text-sm focus:outline-none focus:ring-2 focus:ring-ring"
            />
            {suggestions.length > 0 && (
                <div className="absolute z-10 w-full mt-1 bg-zinc-900 border border-border rounded-lg shadow-lg overflow-hidden">
                    {suggestions.map((w) => (
                        <button
                            key={w}
                            onMouseDown={(e) => {
                                e.preventDefault();
                                onChange(w);
                                setFocused(false);
                            }}
                            className="w-full px-3 py-1.5 text-left text-sm hover:bg-muted transition-colors"
                        >
                            {w}
                        </button>
                    ))}
                </div>
            )}
        </div>
    );
}

export function AnalogyPanel({ model, onSelectWord }: AnalogyPanelProps) {
    const [a, setA] = useState("");
    const [b, setB] = useState("");
    const [aStar, setAStar] = useState("");

    const vocabulary = useMemo(() => model.indexToWord, [model.indexToWord]);

    const results = useMemo(() => {
        const aLower = a.toLowerCase();
        const bLower = b.toLowerCase();
        const asLower = aStar.toLowerCase();
        if (
            !model.wordToIndex.has(aLower) ||
            !model.wordToIndex.has(bLower) ||
            !model.wordToIndex.has(asLower)
        )
            return null;
        return analogy(model, aLower, bLower, asLower, 5);
    }, [model, a, b, aStar]);

    const handleSelectResult = useCallback(
        (word: string) => {
            onSelectWord(word);
        },
        [onSelectWord],
    );

    return (
        <div className="space-y-3">
            <h3 className="text-sm font-medium">Analogy</h3>
            <p className="text-xs text-muted-foreground">
                A is to B as A* is to ???
            </p>

            <div className="grid grid-cols-3 gap-2">
                <WordInput label="A" value={a} onChange={setA} vocabulary={vocabulary} />
                <WordInput label="B" value={b} onChange={setB} vocabulary={vocabulary} />
                <WordInput label="A*" value={aStar} onChange={setAStar} vocabulary={vocabulary} />
            </div>

            {a && b && aStar && (
                <p className="text-sm text-muted-foreground italic">
                    "{a}" is to "{b}" as "{aStar}" is to "???"
                </p>
            )}

            {results && (
                <div className="space-y-1">
                    {results.map((r, i) => (
                        <button
                            key={r.word}
                            onClick={() => handleSelectResult(r.word)}
                            className="w-full flex items-center gap-2 px-2 py-1 rounded hover:bg-muted/50 transition-colors"
                        >
                            <span className="text-xs text-muted-foreground w-4">{i + 1}.</span>
                            <span className="text-sm font-mono font-medium">{r.word}</span>
                            <span className="text-xs text-muted-foreground font-mono ml-auto">
                                {r.similarity.toFixed(3)}
                            </span>
                        </button>
                    ))}
                </div>
            )}
        </div>
    );
}
