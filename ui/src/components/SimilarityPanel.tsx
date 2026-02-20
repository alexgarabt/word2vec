import { useState, useMemo, useCallback } from "react";
import { Search } from "lucide-react";
import type { Word2VecModel } from "@word2vec/module";
import { mostSimilar } from "@word2vec/module";

interface SimilarityPanelProps {
    model: Word2VecModel;
    onSelectWord: (word: string) => void;
}

export function SimilarityPanel({ model, onSelectWord }: SimilarityPanelProps) {
    const [query, setQuery] = useState("");
    const [topN] = useState(15);

    const vocabulary = useMemo(
        () => model.indexToWord,
        [model.indexToWord],
    );

    const suggestions = useMemo(() => {
        if (query.length < 1) return [];
        const lower = query.toLowerCase();
        return vocabulary
            .filter((w) => w.startsWith(lower))
            .slice(0, 8);
    }, [query, vocabulary]);

    const results = useMemo(() => {
        if (!model.wordToIndex.has(query.toLowerCase())) return null;
        return mostSimilar(model, query.toLowerCase(), topN);
    }, [model, query, topN]);

    const maxSim = results ? Math.max(...results.map((r) => Math.abs(r.similarity))) : 1;

    const handleSelect = useCallback(
        (word: string) => {
            setQuery(word);
            onSelectWord(word);
        },
        [onSelectWord],
    );

    return (
        <div className="space-y-3">
            <h3 className="text-sm font-medium">Similarity Search</h3>

            <div className="relative">
                <Search className="absolute left-3 top-1/2 -translate-y-1/2 w-4 h-4 text-muted-foreground" />
                <input
                    type="text"
                    value={query}
                    onChange={(e) => setQuery(e.target.value)}
                    placeholder="Search word..."
                    className="w-full pl-9 pr-3 py-2 bg-zinc-900 border border-border rounded-lg text-sm focus:outline-none focus:ring-2 focus:ring-ring"
                />

                {suggestions.length > 0 && !results && (
                    <div className="absolute z-10 w-full mt-1 bg-zinc-900 border border-border rounded-lg shadow-lg overflow-hidden">
                        {suggestions.map((w) => (
                            <button
                                key={w}
                                onClick={() => handleSelect(w)}
                                className="w-full px-3 py-1.5 text-left text-sm hover:bg-muted transition-colors"
                            >
                                {w}
                            </button>
                        ))}
                    </div>
                )}
            </div>

            {results && (
                <div className="space-y-1">
                    {results.map((r) => (
                        <button
                            key={r.word}
                            onClick={() => handleSelect(r.word)}
                            className="w-full flex items-center gap-2 px-2 py-1 rounded hover:bg-muted/50 transition-colors group"
                        >
                            <span className="text-sm font-mono w-24 truncate text-left group-hover:text-accent">
                                {r.word}
                            </span>
                            <div className="flex-1 h-4 bg-zinc-800 rounded-full overflow-hidden">
                                <div
                                    className="h-full bg-accent/60 rounded-full"
                                    style={{
                                        width: `${(Math.abs(r.similarity) / maxSim) * 100}%`,
                                    }}
                                />
                            </div>
                            <span className="text-xs text-muted-foreground font-mono w-14 text-right">
                                {r.similarity.toFixed(3)}
                            </span>
                        </button>
                    ))}
                </div>
            )}
        </div>
    );
}
