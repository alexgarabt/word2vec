import {
    LineChart,
    Line,
    XAxis,
    YAxis,
    CartesianGrid,
    Tooltip,
    ResponsiveContainer,
} from "recharts";
import type { EpochData } from "../hooks/use-training.tsx";

interface LossChartProps {
    epochs: EpochData[];
}

export function LossChart({ epochs }: LossChartProps) {
    if (epochs.length === 0) return null;

    return (
        <div className="bg-zinc-900 border border-border rounded-lg p-4">
            <h3 className="text-sm font-medium mb-3">Training Loss</h3>
            <ResponsiveContainer width="100%" height={200}>
                <LineChart data={epochs}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#27272a" />
                    <XAxis
                        dataKey="epoch"
                        stroke="#71717a"
                        fontSize={12}
                        tickLine={false}
                    />
                    <YAxis
                        stroke="#71717a"
                        fontSize={12}
                        tickLine={false}
                        domain={["auto", "auto"]}
                    />
                    <Tooltip
                        contentStyle={{
                            backgroundColor: "#18181b",
                            border: "1px solid #27272a",
                            borderRadius: "0.5rem",
                            fontSize: "12px",
                        }}
                    />
                    <Line
                        type="monotone"
                        dataKey="avgLoss"
                        stroke="#8b5cf6"
                        strokeWidth={2}
                        dot={{ fill: "#8b5cf6", r: 3 }}
                        name="Avg Loss"
                    />
                </LineChart>
            </ResponsiveContainer>
        </div>
    );
}
