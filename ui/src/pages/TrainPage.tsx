import { useNavigate } from "react-router-dom";
import { FileUpload } from "../components/FileUpload.tsx";
import { ConfigPanel } from "../components/ConfigPanel.tsx";
import { TrainingProgress } from "../components/TrainingProgress.tsx";
import { LossChart } from "../components/LossChart.tsx";
import { useTraining } from "../hooks/use-training.tsx";
import { Play, Square, RotateCcw, ArrowRight } from "lucide-react";

export function TrainPage() {
    const { state, setText, setConfig, startTraining, cancelTraining, reset } =
        useTraining();
    const navigate = useNavigate();

    const isTraining = state.status === "training";
    const isDone = state.status === "done";
    const canStart =
        state.status === "configuring" && state.text.trim().length > 0;

    return (
        <div className="max-w-3xl mx-auto p-6 space-y-6">
            <section className="space-y-2">
                <h2 className="text-xl font-bold">1. Load Training Text</h2>
                <FileUpload
                    onTextLoaded={setText}
                    disabled={isTraining}
                />
            </section>

            {(state.status === "configuring" ||
                state.status === "training" ||
                state.status === "done") && (
                <section className="space-y-2">
                    <h2 className="text-xl font-bold">2. Configure</h2>
                    <ConfigPanel
                        config={state.config}
                        onChange={setConfig}
                        disabled={isTraining || isDone}
                    />
                </section>
            )}

            {/* Controls */}
            <div className="flex gap-3">
                {canStart && (
                    <button
                        onClick={startTraining}
                        className="flex items-center gap-2 px-5 py-2.5 rounded-lg bg-accent text-accent-foreground font-medium hover:bg-accent/90 transition-colors"
                    >
                        <Play className="w-4 h-4" />
                        Start Training
                    </button>
                )}

                {isTraining && (
                    <button
                        onClick={cancelTraining}
                        className="flex items-center gap-2 px-5 py-2.5 rounded-lg bg-destructive text-white font-medium hover:bg-destructive/90 transition-colors"
                    >
                        <Square className="w-4 h-4" />
                        Stop
                    </button>
                )}

                {isDone && (
                    <>
                        <button
                            onClick={() => navigate("/explore")}
                            className="flex items-center gap-2 px-5 py-2.5 rounded-lg bg-accent text-accent-foreground font-medium hover:bg-accent/90 transition-colors"
                        >
                            <ArrowRight className="w-4 h-4" />
                            Explore Embeddings
                        </button>
                        <button
                            onClick={reset}
                            className="flex items-center gap-2 px-5 py-2.5 rounded-lg bg-muted text-muted-foreground font-medium hover:bg-muted/80 transition-colors"
                        >
                            <RotateCcw className="w-4 h-4" />
                            Reset
                        </button>
                    </>
                )}
            </div>

            {state.error && (
                <div className="p-4 bg-destructive/10 border border-destructive/20 rounded-lg text-destructive text-sm">
                    {state.error}
                </div>
            )}

            {(isTraining || isDone) && (
                <section className="space-y-4">
                    <h2 className="text-xl font-bold">3. Training</h2>
                    <TrainingProgress
                        progress={state.progress}
                        epochs={state.epochs}
                        vocabSize={state.vocabSize}
                        corpusTokens={state.corpusTokens}
                        latestPair={state.latestPair}
                    />
                    <LossChart epochs={state.epochs} />
                </section>
            )}
        </div>
    );
}
