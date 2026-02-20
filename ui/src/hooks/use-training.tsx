import {
    createContext,
    useContext,
    useReducer,
    useRef,
    useCallback,
    type ReactNode,
} from "react";
import type { Word2VecConfig, Word2VecModel, TrainingEventPairDebug } from "@word2vec/module";
import type { WorkerOutMessage } from "../workers/messages.ts";

export interface EpochData {
    epoch: number;
    avgLoss: number;
    learningRate: number;
    pairs: number;
}

export type TrainingStatus = "idle" | "configuring" | "training" | "done" | "error";

export interface TrainingState {
    status: TrainingStatus;
    text: string;
    config: Partial<Word2VecConfig>;
    vocabSize: number;
    corpusTokens: number;
    rawTokens: number;
    epochs: EpochData[];
    progress: number;
    model: Word2VecModel | null;
    error: string | null;
    latestPair: TrainingEventPairDebug | null;
}

type Action =
    | { type: "SET_TEXT"; text: string }
    | { type: "SET_CONFIG"; config: Partial<Word2VecConfig> }
    | { type: "START" }
    | { type: "INIT"; vocabSize: number; corpusTokens: number; rawTokens: number; config: Word2VecConfig }
    | { type: "EPOCH"; data: EpochData; progress: number }
    | { type: "DEBUG_PAIR"; data: TrainingEventPairDebug }
    | { type: "DONE"; model: Word2VecModel }
    | { type: "ERROR"; message: string }
    | { type: "RESET" };

const initialState: TrainingState = {
    status: "idle",
    text: "",
    config: {},
    vocabSize: 0,
    corpusTokens: 0,
    rawTokens: 0,
    epochs: [],
    progress: 0,
    model: null,
    error: null,
    latestPair: null,
};

function reducer(state: TrainingState, action: Action): TrainingState {
    switch (action.type) {
        case "SET_TEXT":
            return { ...state, text: action.text, status: action.text ? "configuring" : "idle" };
        case "SET_CONFIG":
            return { ...state, config: action.config };
        case "START":
            return { ...state, status: "training", epochs: [], progress: 0, error: null, model: null, latestPair: null };
        case "INIT":
            return { ...state, vocabSize: action.vocabSize, corpusTokens: action.corpusTokens, rawTokens: action.rawTokens, config: action.config };
        case "EPOCH":
            return { ...state, epochs: [...state.epochs, action.data], progress: action.progress };
        case "DEBUG_PAIR":
            return { ...state, latestPair: action.data };
        case "DONE":
            return { ...state, status: "done", model: action.model, progress: 1 };
        case "ERROR":
            return { ...state, status: "error", error: action.message };
        case "RESET":
            return { ...initialState };
    }
}

interface TrainingContextValue {
    state: TrainingState;
    setText: (text: string) => void;
    setConfig: (config: Partial<Word2VecConfig>) => void;
    startTraining: () => void;
    cancelTraining: () => void;
    reset: () => void;
}

const TrainingContext = createContext<TrainingContextValue | null>(null);

export function TrainingProvider({ children }: { children: ReactNode }) {
    const [state, dispatch] = useReducer(reducer, initialState);
    const workerRef = useRef<Worker | null>(null);

    const setText = useCallback((text: string) => {
        dispatch({ type: "SET_TEXT", text });
    }, []);

    const setConfig = useCallback((config: Partial<Word2VecConfig>) => {
        dispatch({ type: "SET_CONFIG", config });
    }, []);

    const startTraining = useCallback(() => {
        if (workerRef.current) {
            workerRef.current.terminate();
        }

        dispatch({ type: "START" });

        const worker = new Worker(
            new URL("../workers/training.worker.ts", import.meta.url),
            { type: "module" },
        );
        workerRef.current = worker;

        worker.onmessage = (e: MessageEvent<WorkerOutMessage>) => {
            const msg = e.data;
            switch (msg.type) {
                case "init":
                    dispatch({
                        type: "INIT",
                        vocabSize: msg.vocabSize,
                        corpusTokens: msg.corpusTokens,
                        rawTokens: msg.rawTokens,
                        config: msg.config,
                    });
                    break;
                case "epoch":
                    dispatch({
                        type: "EPOCH",
                        data: {
                            epoch: msg.epoch,
                            avgLoss: msg.avgLoss,
                            learningRate: msg.learningRate,
                            pairs: msg.pairs,
                        },
                        progress: msg.progress,
                    });
                    break;
                case "debug:pair":
                    dispatch({ type: "DEBUG_PAIR", data: msg.data });
                    break;
                case "done":
                    dispatch({ type: "DONE", model: msg.model });
                    worker.terminate();
                    workerRef.current = null;
                    break;
                case "error":
                    dispatch({ type: "ERROR", message: msg.message });
                    worker.terminate();
                    workerRef.current = null;
                    break;
            }
        };

        worker.onerror = (e) => {
            dispatch({ type: "ERROR", message: e.message ?? "Worker error" });
            worker.terminate();
            workerRef.current = null;
        };

        worker.postMessage({
            type: "start",
            text: state.text,
            config: state.config,
        });
    }, [state.text, state.config]);

    const cancelTraining = useCallback(() => {
        if (workerRef.current) {
            workerRef.current.postMessage({ type: "cancel" });
            workerRef.current.terminate();
            workerRef.current = null;
        }
        dispatch({ type: "RESET" });
    }, []);

    const reset = useCallback(() => {
        if (workerRef.current) {
            workerRef.current.terminate();
            workerRef.current = null;
        }
        dispatch({ type: "RESET" });
    }, []);

    return (
        <TrainingContext value={{
            state,
            setText,
            setConfig,
            startTraining,
            cancelTraining,
            reset,
        }}>
            {children}
        </TrainingContext>
    );
}

export function useTraining(): TrainingContextValue {
    const ctx = useContext(TrainingContext);
    if (!ctx) throw new Error("useTraining must be used within TrainingProvider");
    return ctx;
}
