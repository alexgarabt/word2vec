import { useMemo } from "react";
import type { Word2VecModel } from "@word2vec/module";
import { mostSimilar, getEmbedding } from "@word2vec/module";

interface WordInspectorProps {
    model: Word2VecModel;
    word: string;
    onSelectWord: (word: string) => void;
}

export function WordInspector({ model, word, onSelectWord }: WordInspectorProps) {
    const idx = model.wordToIndex.get(word);

    const embedding = useMemo(
        () => (idx !== undefined ? getEmbedding(model, word) : null),
        [model, word, idx],
    );

    const similar = useMemo(
        () => (idx !== undefined ? mostSimilar(model, word, 10) : []),
        [model, word, idx],
    );

    const count = idx !== undefined ? model.vocab[idx]?.count ?? 0 : 0;

    if (idx === undefined || !embedding) return null;

    // Normalize embedding for heatmap
    const absMax = Math.max(...embedding.map(Math.abs));

    return (
        <div className="bg-zinc-900 border border-border rounded-lg p-4 space-y-3">
            <div className="flex items-center justify-between">
                <h3 className="text-lg font-bold font-mono text-accent">{word}</h3>
                <span className="text-xs text-muted-foreground">freq: {count}</span>
            </div>

            {/* Embedding heatmap */}
            <div>
                <p className="text-xs text-muted-foreground mb-1">Embedding vector</p>
                <div className="flex flex-wrap gap-px">
                    {embedding.map((v, i) => {
                        const normalized = v / (absMax || 1);
                        const r = normalized > 0 ? Math.round(normalized * 255) : 0;
                        const b = normalized < 0 ? Math.round(-normalized * 255) : 0;
                        return (
                            <div
                                key={i}
                                className="w-2 h-4 rounded-[1px]"
                                style={{ backgroundColor: `rgb(${r}, 0, ${b})` }}
                                title={`d[${i}] = ${v.toFixed(4)}`}
                            />
                        );
                    })}
                </div>
            </div>

            {/* Top similar */}
            <div>
                <p className="text-xs text-muted-foreground mb-1">Most similar</p>
                <div className="flex flex-wrap gap-1">
                    {similar.map((r) => (
                        <button
                            key={r.word}
                            onClick={() => onSelectWord(r.word)}
                            className="px-2 py-0.5 bg-zinc-800 rounded text-xs font-mono hover:bg-accent hover:text-accent-foreground transition-colors"
                        >
                            {r.word}
                            <span className="text-muted-foreground ml-1">
                                {r.similarity.toFixed(2)}
                            </span>
                        </button>
                    ))}
                </div>
            </div>
        </div>
    );
}
