import { useState, useCallback } from "react";
import { Navigate } from "react-router-dom";
import { useTraining } from "../hooks/use-training.tsx";
import { EmbeddingMap } from "../components/EmbeddingMap.tsx";
import { SimilarityPanel } from "../components/SimilarityPanel.tsx";
import { AnalogyPanel } from "../components/AnalogyPanel.tsx";
import { WordInspector } from "../components/WordInspector.tsx";
import { VocabTable } from "../components/VocabTable.tsx";

export function ExplorePage() {
    const { state } = useTraining();
    const [selectedWord, setSelectedWord] = useState<string | null>(null);

    const handleSelectWord = useCallback((word: string | null) => {
        setSelectedWord(word);
    }, []);

    if (state.status !== "done" || !state.model) {
        return <Navigate to="/" replace />;
    }

    const model = state.model;

    return (
        <div className="p-6 space-y-6">
            <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
                {/* Map (2/3) */}
                <div className="lg:col-span-2 space-y-4">
                    <EmbeddingMap
                        model={model}
                        selectedWord={selectedWord}
                        onSelectWord={handleSelectWord}
                    />

                    {selectedWord && (
                        <WordInspector
                            model={model}
                            word={selectedWord}
                            onSelectWord={(w) => handleSelectWord(w)}
                        />
                    )}
                </div>

                {/* Sidebar (1/3) */}
                <div className="space-y-6">
                    <SimilarityPanel model={model} onSelectWord={(w) => handleSelectWord(w)} />
                    <AnalogyPanel model={model} onSelectWord={(w) => handleSelectWord(w)} />
                    <VocabTable model={model} onSelectWord={(w) => handleSelectWord(w)} />
                </div>
            </div>
        </div>
    );
}
