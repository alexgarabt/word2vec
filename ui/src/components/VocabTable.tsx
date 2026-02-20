import { useState, useMemo } from "react";
import type { Word2VecModel } from "@word2vec/module";

interface VocabTableProps {
    model: Word2VecModel;
    onSelectWord: (word: string) => void;
}

type SortKey = "word" | "count" | "index";
type SortDir = "asc" | "desc";

export function VocabTable({ model, onSelectWord }: VocabTableProps) {
    const [sortKey, setSortKey] = useState<SortKey>("count");
    const [sortDir, setSortDir] = useState<SortDir>("desc");
    const [filter, setFilter] = useState("");

    const data = useMemo(() => {
        let entries = model.vocab.map((v, i) => ({
            word: v.word,
            count: v.count,
            index: i,
        }));

        if (filter) {
            const lower = filter.toLowerCase();
            entries = entries.filter((e) => e.word.includes(lower));
        }

        entries.sort((a, b) => {
            const aVal = a[sortKey];
            const bVal = b[sortKey];
            if (typeof aVal === "string" && typeof bVal === "string") {
                return sortDir === "asc"
                    ? aVal.localeCompare(bVal)
                    : bVal.localeCompare(aVal);
            }
            return sortDir === "asc"
                ? (aVal as number) - (bVal as number)
                : (bVal as number) - (aVal as number);
        });

        return entries;
    }, [model.vocab, sortKey, sortDir, filter]);

    const toggleSort = (key: SortKey) => {
        if (sortKey === key) {
            setSortDir((d) => (d === "asc" ? "desc" : "asc"));
        } else {
            setSortKey(key);
            setSortDir(key === "word" ? "asc" : "desc");
        }
    };

    const arrow = (key: SortKey) =>
        sortKey === key ? (sortDir === "asc" ? " ↑" : " ↓") : "";

    return (
        <div className="space-y-2">
            <div className="flex items-center justify-between">
                <h3 className="text-sm font-medium">
                    Vocabulary ({model.vocab.length} words)
                </h3>
                <input
                    type="text"
                    value={filter}
                    onChange={(e) => setFilter(e.target.value)}
                    placeholder="Filter..."
                    className="px-2 py-1 bg-zinc-900 border border-border rounded text-xs focus:outline-none focus:ring-1 focus:ring-ring w-32"
                />
            </div>

            <div className="bg-zinc-900 border border-border rounded-lg overflow-hidden max-h-64 overflow-y-auto">
                <table className="w-full text-xs">
                    <thead className="sticky top-0 bg-zinc-800">
                        <tr>
                            <th
                                className="text-left px-3 py-1.5 cursor-pointer hover:text-accent"
                                onClick={() => toggleSort("index")}
                            >
                                #{arrow("index")}
                            </th>
                            <th
                                className="text-left px-3 py-1.5 cursor-pointer hover:text-accent"
                                onClick={() => toggleSort("word")}
                            >
                                Word{arrow("word")}
                            </th>
                            <th
                                className="text-right px-3 py-1.5 cursor-pointer hover:text-accent"
                                onClick={() => toggleSort("count")}
                            >
                                Count{arrow("count")}
                            </th>
                        </tr>
                    </thead>
                    <tbody>
                        {data.slice(0, 200).map((entry) => (
                            <tr
                                key={entry.word}
                                onClick={() => onSelectWord(entry.word)}
                                className="hover:bg-muted/50 cursor-pointer transition-colors"
                            >
                                <td className="px-3 py-1 text-muted-foreground">{entry.index}</td>
                                <td className="px-3 py-1 font-mono">{entry.word}</td>
                                <td className="px-3 py-1 text-right text-muted-foreground">
                                    {entry.count.toLocaleString()}
                                </td>
                            </tr>
                        ))}
                    </tbody>
                </table>
            </div>
        </div>
    );
}
