import { useRef, useEffect, useCallback, useState, type MouseEvent, type WheelEvent } from "react";
import type { Word2VecModel } from "@word2vec/module";
import { pcaProject2D, tsneProject2D } from "@word2vec/module";
import { cn } from "../lib/utils.ts";

type ProjectionMethod = "pca" | "tsne";

interface EmbeddingMapProps {
    model: Word2VecModel;
    selectedWord: string | null;
    onSelectWord: (word: string | null) => void;
}

interface Transform {
    x: number;
    y: number;
    scale: number;
}

export function EmbeddingMap({
    model,
    selectedWord,
    onSelectWord,
}: EmbeddingMapProps) {
    const canvasRef = useRef<HTMLCanvasElement>(null);
    const [transform, setTransform] = useState<Transform>({ x: 0, y: 0, scale: 1 });
    const [hoveredWord, setHoveredWord] = useState<string | null>(null);
    const [isDragging, setIsDragging] = useState(false);
    const dragStart = useRef({ x: 0, y: 0, tx: 0, ty: 0 });
    const [projectionMethod, setProjectionMethod] = useState<ProjectionMethod>("pca");
    const [points, setPoints] = useState<[number, number][] | null>(null);
    const [computing, setComputing] = useState(false);

    // Compute projection
    useEffect(() => {
        setComputing(true);
        // Use requestAnimationFrame to avoid blocking the UI for PCA,
        // and for t-SNE we do it in a timeout to keep the UI responsive
        const timeoutId = setTimeout(() => {
            const projected =
                projectionMethod === "pca"
                    ? pcaProject2D(model.W)
                    : tsneProject2D(model.W, 30, 300, 10);
            setPoints(projected);
            setComputing(false);
            setTransform({ x: 0, y: 0, scale: 1 });
        }, 0);
        return () => clearTimeout(timeoutId);
    }, [model, projectionMethod]);

    // Find word under cursor
    const findWordAt = useCallback(
        (canvasX: number, canvasY: number): string | null => {
            if (!points) return null;
            const canvas = canvasRef.current;
            if (!canvas) return null;

            const rect = canvas.getBoundingClientRect();
            const w = rect.width;
            const h = rect.height;
            const pad = 40;

            let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
            for (const [px, py] of points) {
                if (px < minX) minX = px;
                if (px > maxX) maxX = px;
                if (py < minY) minY = py;
                if (py > maxY) maxY = py;
            }
            const rangeX = maxX - minX || 1;
            const rangeY = maxY - minY || 1;

            let bestDist = 15;
            let bestWord: string | null = null;

            for (let i = 0; i < points.length; i++) {
                const [px, py] = points[i]!;
                const sx = pad + ((px - minX) / rangeX) * (w - 2 * pad);
                const sy = pad + ((py - minY) / rangeY) * (h - 2 * pad);
                const tx = (sx - w / 2) * transform.scale + w / 2 + transform.x;
                const ty = (sy - h / 2) * transform.scale + h / 2 + transform.y;

                const dist = Math.hypot(canvasX - tx, canvasY - ty);
                if (dist < bestDist) {
                    bestDist = dist;
                    bestWord = model.indexToWord[i]!;
                }
            }

            return bestWord;
        },
        [points, model.indexToWord, transform],
    );

    // Draw
    useEffect(() => {
        if (!points) return;
        const canvas = canvasRef.current;
        if (!canvas) return;
        const ctx = canvas.getContext("2d");
        if (!ctx) return;

        const dpr = window.devicePixelRatio || 1;
        const rect = canvas.getBoundingClientRect();
        canvas.width = rect.width * dpr;
        canvas.height = rect.height * dpr;
        ctx.scale(dpr, dpr);

        const w = rect.width;
        const h = rect.height;
        const pad = 40;

        ctx.clearRect(0, 0, w, h);

        // Background
        ctx.fillStyle = "#09090b";
        ctx.fillRect(0, 0, w, h);

        let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
        for (const [px, py] of points) {
            if (px < minX) minX = px;
            if (px > maxX) maxX = px;
            if (py < minY) minY = py;
            if (py > maxY) maxY = py;
        }
        const rangeX = maxX - minX || 1;
        const rangeY = maxY - minY || 1;

        const maxCount = Math.max(...model.vocab.map((v) => v.count));

        for (let i = 0; i < points.length; i++) {
            const [px, py] = points[i]!;
            const word = model.indexToWord[i]!;
            const count = model.vocab[i]?.count ?? 1;

            const sx = pad + ((px - minX) / rangeX) * (w - 2 * pad);
            const sy = pad + ((py - minY) / rangeY) * (h - 2 * pad);
            const tx = (sx - w / 2) * transform.scale + w / 2 + transform.x;
            const ty = (sy - h / 2) * transform.scale + h / 2 + transform.y;

            const intensity = Math.log(count + 1) / Math.log(maxCount + 1);
            const r = Math.round(139 + (255 - 139) * intensity);
            const g = Math.round(92 * (1 - intensity));
            const b = Math.round(246 - 100 * intensity);

            const isSelected = word === selectedWord;
            const isHovered = word === hoveredWord;
            const radius = isSelected || isHovered ? 5 : 3;

            ctx.beginPath();
            ctx.arc(tx, ty, radius, 0, Math.PI * 2);
            ctx.fillStyle = isSelected
                ? "#f59e0b"
                : isHovered
                  ? "#ffffff"
                  : `rgb(${r},${g},${b})`;
            ctx.fill();

            if (isSelected || isHovered || transform.scale > 3) {
                ctx.font = "11px monospace";
                ctx.fillStyle = isSelected ? "#f59e0b" : "#e4e4e7";
                ctx.fillText(word, tx + 6, ty - 6);
            }
        }
    }, [points, model, transform, selectedWord, hoveredWord]);

    const handleMouseMove = useCallback(
        (e: MouseEvent<HTMLCanvasElement>) => {
            const rect = canvasRef.current?.getBoundingClientRect();
            if (!rect) return;
            const x = e.clientX - rect.left;
            const y = e.clientY - rect.top;

            if (isDragging) {
                setTransform((t) => ({
                    ...t,
                    x: t.x + (x - dragStart.current.x),
                    y: t.y + (y - dragStart.current.y),
                }));
                dragStart.current.x = x;
                dragStart.current.y = y;
                return;
            }

            setHoveredWord(findWordAt(x, y));
        },
        [isDragging, findWordAt],
    );

    const handleMouseDown = useCallback(
        (e: MouseEvent<HTMLCanvasElement>) => {
            const rect = canvasRef.current?.getBoundingClientRect();
            if (!rect) return;
            setIsDragging(true);
            dragStart.current = {
                x: e.clientX - rect.left,
                y: e.clientY - rect.top,
                tx: transform.x,
                ty: transform.y,
            };
        },
        [transform],
    );

    const handleMouseUp = useCallback(() => setIsDragging(false), []);

    const handleClick = useCallback(
        (e: MouseEvent<HTMLCanvasElement>) => {
            const rect = canvasRef.current?.getBoundingClientRect();
            if (!rect) return;
            const word = findWordAt(e.clientX - rect.left, e.clientY - rect.top);
            onSelectWord(word);
        },
        [findWordAt, onSelectWord],
    );

    const handleWheel = useCallback((e: WheelEvent<HTMLCanvasElement>) => {
        e.preventDefault();
        const factor = e.deltaY > 0 ? 0.9 : 1.1;
        setTransform((t) => ({
            ...t,
            scale: Math.max(0.1, Math.min(50, t.scale * factor)),
        }));
    }, []);

    return (
        <div className="relative bg-zinc-900 border border-border rounded-lg overflow-hidden">
            {computing && (
                <div className="absolute inset-0 flex items-center justify-center bg-zinc-950/80 z-10">
                    <p className="text-sm text-muted-foreground animate-pulse">
                        Computing {projectionMethod.toUpperCase()} projection...
                    </p>
                </div>
            )}
            <canvas
                ref={canvasRef}
                className="w-full h-[500px] cursor-crosshair"
                onMouseMove={handleMouseMove}
                onMouseDown={handleMouseDown}
                onMouseUp={handleMouseUp}
                onMouseLeave={handleMouseUp}
                onClick={handleClick}
                onWheel={handleWheel}
            />
            <div className="absolute top-2 right-2 flex gap-1">
                <button
                    onClick={() => setProjectionMethod("pca")}
                    className={cn(
                        "px-2 py-1 text-xs rounded transition-colors",
                        projectionMethod === "pca"
                            ? "bg-accent text-accent-foreground"
                            : "bg-zinc-800 hover:bg-zinc-700",
                    )}
                >
                    PCA
                </button>
                <button
                    onClick={() => setProjectionMethod("tsne")}
                    className={cn(
                        "px-2 py-1 text-xs rounded transition-colors",
                        projectionMethod === "tsne"
                            ? "bg-accent text-accent-foreground"
                            : "bg-zinc-800 hover:bg-zinc-700",
                    )}
                >
                    t-SNE
                </button>
                <button
                    onClick={() => setTransform({ x: 0, y: 0, scale: 1 })}
                    className="px-2 py-1 bg-zinc-800 text-xs rounded hover:bg-zinc-700 transition-colors"
                >
                    Reset
                </button>
            </div>
            {hoveredWord && (
                <div className="absolute bottom-2 left-2 px-2 py-1 bg-zinc-800/90 text-xs rounded font-mono">
                    {hoveredWord}
                </div>
            )}
        </div>
    );
}
