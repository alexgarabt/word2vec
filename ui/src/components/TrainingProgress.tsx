import { cn } from "../lib/utils.ts";
import type { EpochData } from "../hooks/use-training.tsx";
import type { TrainingEventPairDebug } from "@word2vec/module";

interface TrainingProgressProps {
    progress: number;
    epochs: EpochData[];
    vocabSize: number;
    corpusTokens: number;
    latestPair: TrainingEventPairDebug | null;
}

export function TrainingProgress({ progress, epochs, vocabSize, corpusTokens, latestPair }: TrainingProgressProps) {
    const latest = epochs[epochs.length - 1];

    return (
        <div className="space-y-3">
            {/* Progress bar */}
            <div className="space-y-1">
                <div className="flex justify-between text-xs text-muted-foreground">
                    <span>
                        {latest
                            ? `Epoch ${latest.epoch} / ${epochs.length > 0 ? Math.max(...epochs.map((e) => e.epoch)) : "?"}`
                            : "Starting..."}
                    </span>
                    <span>{(progress * 100).toFixed(1)}%</span>
                </div>
                <div className="h-2 bg-muted rounded-full overflow-hidden">
                    <div
                        className={cn(
                            "h-full bg-accent rounded-full transition-all duration-300",
                        )}
                        style={{ width: `${progress * 100}%` }}
                    />
                </div>
            </div>

            {/* Stats */}
            <div className="grid grid-cols-4 gap-3 text-center">
                <Stat label="Vocab" value={vocabSize.toLocaleString()} />
                <Stat label="Tokens" value={corpusTokens.toLocaleString()} />
                <Stat
                    label="Loss"
                    value={latest ? latest.avgLoss.toFixed(4) : "—"}
                />
                <Stat
                    label="LR"
                    value={latest ? latest.learningRate.toFixed(5) : "—"}
                />
            </div>

            {/* Live pair debug */}
            {latestPair && (
                <div className="bg-zinc-900 border border-border rounded-lg p-3 text-xs font-mono space-y-1">
                    <div className="flex items-center gap-2">
                        <span className="text-accent">target:</span>
                        <span className="text-foreground font-bold">{latestPair.target}</span>
                        <span className="text-muted-foreground">→</span>
                        <span className="text-green-400">+{latestPair.contextPos}</span>
                        <span className="text-muted-foreground">|</span>
                        <span className="text-red-400">
                            -{latestPair.negatives.slice(0, 3).join(", ")}
                            {latestPair.negatives.length > 3 && "..."}
                        </span>
                    </div>
                    <div className="flex gap-4 text-muted-foreground">
                        <span>dot: {latestPair.dotPos.toFixed(3)}</span>
                        <span>σ: {latestPair.sigmaPos.toFixed(3)}</span>
                        <span>loss: {latestPair.pairLoss.toFixed(3)}</span>
                    </div>
                </div>
            )}
        </div>
    );
}

function Stat({ label, value }: { label: string; value: string }) {
    return (
        <div className="bg-zinc-900 rounded-lg p-2">
            <p className="text-xs text-muted-foreground">{label}</p>
            <p className="text-sm font-mono font-medium">{value}</p>
        </div>
    );
}
