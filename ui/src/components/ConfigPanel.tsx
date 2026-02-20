import { useCallback } from "react";
import type { Word2VecConfig } from "@word2vec/module";

interface ConfigPanelProps {
    config: Partial<Word2VecConfig>;
    onChange: (config: Partial<Word2VecConfig>) => void;
    disabled?: boolean;
}

const DEFAULTS: Word2VecConfig = {
    debug: false,
    d: 100,
    L: 5,
    k: 10,
    alpha: 0.75,
    eta: 0.025,
    epochs: 5,
    minCount: 2,
};

const PRESETS: Record<string, Partial<Word2VecConfig>> = {
    Quick: { d: 50, L: 3, k: 5, epochs: 3, eta: 0.03 },
    Standard: { d: 100, L: 5, k: 10, epochs: 5, eta: 0.025 },
    Deep: { d: 200, L: 8, k: 15, epochs: 20, eta: 0.02 },
};

interface SliderRowProps {
    label: string;
    description: string;
    value: number;
    min: number;
    max: number;
    step: number;
    onChange: (v: number) => void;
    disabled?: boolean;
    format?: (v: number) => string;
}

function SliderRow({ label, description, value, min, max, step, onChange, disabled, format }: SliderRowProps) {
    return (
        <div className="space-y-1">
            <div className="flex justify-between text-sm">
                <span className="font-medium">{label}</span>
                <span className="text-muted-foreground font-mono">
                    {format ? format(value) : value}
                </span>
            </div>
            <input
                type="range"
                min={min}
                max={max}
                step={step}
                value={value}
                onChange={(e) => onChange(Number(e.target.value))}
                disabled={disabled}
                className="w-full accent-accent"
            />
            <p className="text-xs text-muted-foreground">{description}</p>
        </div>
    );
}

export function ConfigPanel({ config, onChange, disabled }: ConfigPanelProps) {
    const merged = { ...DEFAULTS, ...config };

    const set = useCallback(
        <K extends keyof Word2VecConfig>(key: K, val: Word2VecConfig[K]) => {
            onChange({ ...config, [key]: val });
        },
        [config, onChange],
    );

    return (
        <div className="space-y-4">
            <div className="flex gap-2">
                {Object.entries(PRESETS).map(([name, preset]) => (
                    <button
                        key={name}
                        onClick={() => onChange(preset)}
                        disabled={disabled}
                        className="px-3 py-1 rounded-md text-xs font-medium bg-muted text-muted-foreground hover:bg-muted/80 hover:text-foreground transition-colors disabled:opacity-50"
                    >
                        {name}
                    </button>
                ))}
            </div>

            <div className="grid gap-4 sm:grid-cols-2">
                <SliderRow
                    label="Dimensions (d)"
                    description="Embedding vector size"
                    value={merged.d}
                    min={10}
                    max={300}
                    step={10}
                    onChange={(v) => set("d", v)}
                    disabled={disabled}
                />
                <SliderRow
                    label="Window Size (L)"
                    description="Max context window half-size"
                    value={merged.L}
                    min={1}
                    max={10}
                    step={1}
                    onChange={(v) => set("L", v)}
                    disabled={disabled}
                />
                <SliderRow
                    label="Negative Samples (k)"
                    description="Negatives per positive pair"
                    value={merged.k}
                    min={1}
                    max={25}
                    step={1}
                    onChange={(v) => set("k", v)}
                    disabled={disabled}
                />
                <SliderRow
                    label="Learning Rate (η)"
                    description="Initial learning rate"
                    value={merged.eta}
                    min={0.001}
                    max={0.1}
                    step={0.001}
                    onChange={(v) => set("eta", v)}
                    disabled={disabled}
                    format={(v) => v.toFixed(3)}
                />
                <SliderRow
                    label="Epochs"
                    description="Full passes over corpus"
                    value={merged.epochs}
                    min={1}
                    max={50}
                    step={1}
                    onChange={(v) => set("epochs", v)}
                    disabled={disabled}
                />
                <SliderRow
                    label="Min Count"
                    description="Discard words below this frequency"
                    value={merged.minCount}
                    min={1}
                    max={10}
                    step={1}
                    onChange={(v) => set("minCount", v)}
                    disabled={disabled}
                />
            </div>
        </div>
    );
}
