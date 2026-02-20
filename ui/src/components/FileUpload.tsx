import { useCallback, useState, type DragEvent } from "react";
import { Upload, FileText, X, Plus } from "lucide-react";
import { cn } from "../lib/utils.ts";

interface Document {
    id: string;
    name: string;
    text: string;
    wordCount: number;
}

interface FileUploadProps {
    onTextLoaded: (text: string) => void;
    disabled?: boolean;
}

let nextId = 0;

export function FileUpload({ onTextLoaded, disabled }: FileUploadProps) {
    const [documents, setDocuments] = useState<Document[]>([]);
    const [dragOver, setDragOver] = useState(false);
    const [pasteMode, setPasteMode] = useState(false);
    const [pasteText, setPasteText] = useState("");

    const emitCombined = useCallback(
        (docs: Document[]) => {
            onTextLoaded(docs.map((d) => d.text).join("\n"));
        },
        [onTextLoaded],
    );

    const addDocument = useCallback(
        (text: string, name: string) => {
            const wordCount = text.split(/\s+/).filter(Boolean).length;
            if (wordCount === 0) return;
            const doc: Document = { id: String(++nextId), name, text, wordCount };
            setDocuments((prev) => {
                const next = [...prev, doc];
                emitCombined(next);
                return next;
            });
        },
        [emitCombined],
    );

    const removeDocument = useCallback(
        (id: string) => {
            setDocuments((prev) => {
                const next = prev.filter((d) => d.id !== id);
                emitCombined(next);
                return next;
            });
        },
        [emitCombined],
    );

    const clearAll = useCallback(() => {
        setDocuments([]);
        onTextLoaded("");
    }, [onTextLoaded]);

    const readFile = useCallback(
        (file: File) => {
            const reader = new FileReader();
            reader.onload = () => addDocument(reader.result as string, file.name);
            reader.readAsText(file);
        },
        [addDocument],
    );

    const readFiles = useCallback(
        (files: FileList) => {
            for (let i = 0; i < files.length; i++) {
                readFile(files[i]!);
            }
        },
        [readFile],
    );

    const handleDrop = useCallback(
        (e: DragEvent) => {
            e.preventDefault();
            setDragOver(false);
            if (e.dataTransfer.files.length > 0) readFiles(e.dataTransfer.files);
        },
        [readFiles],
    );

    const handleDragOver = useCallback((e: DragEvent) => {
        e.preventDefault();
        setDragOver(true);
    }, []);

    const handleDragLeave = useCallback(() => setDragOver(false), []);

    const openFilePicker = useCallback(() => {
        const input = document.createElement("input");
        input.type = "file";
        input.accept = ".txt,.md,.csv";
        input.multiple = true;
        input.onchange = () => {
            if (input.files && input.files.length > 0) readFiles(input.files);
        };
        input.click();
    }, [readFiles]);

    const totalWords = documents.reduce((sum, d) => sum + d.wordCount, 0);

    // Paste mode
    if (pasteMode) {
        return (
            <div className="space-y-3">
                <textarea
                    className="w-full h-48 bg-zinc-900 border border-border rounded-lg p-3 text-sm font-mono resize-none focus:outline-none focus:ring-2 focus:ring-ring"
                    placeholder="Paste your training text here..."
                    value={pasteText}
                    onChange={(e) => setPasteText(e.target.value)}
                    disabled={disabled}
                />
                <div className="flex gap-2">
                    <button
                        className="px-4 py-2 rounded-md bg-accent text-accent-foreground text-sm font-medium hover:bg-accent/90 disabled:opacity-50"
                        onClick={() => {
                            addDocument(pasteText, `pasted text ${documents.length + 1}`);
                            setPasteText("");
                            setPasteMode(false);
                        }}
                        disabled={disabled || !pasteText.trim()}
                    >
                        Add Text
                    </button>
                    <button
                        className="px-4 py-2 rounded-md bg-muted text-muted-foreground text-sm font-medium hover:bg-muted/80"
                        onClick={() => setPasteMode(false)}
                    >
                        Cancel
                    </button>
                </div>
            </div>
        );
    }

    return (
        <div className="space-y-3">
            {/* Document list */}
            {documents.length > 0 && (
                <div className="space-y-2">
                    {documents.map((doc) => (
                        <div
                            key={doc.id}
                            className="flex items-center gap-3 px-3 py-2 bg-zinc-900 border border-border rounded-lg"
                        >
                            <FileText className="w-4 h-4 text-accent shrink-0" />
                            <div className="flex-1 min-w-0">
                                <p className="text-sm font-medium truncate">{doc.name}</p>
                                <p className="text-xs text-muted-foreground">
                                    {doc.wordCount.toLocaleString()} words
                                </p>
                            </div>
                            {!disabled && (
                                <button
                                    onClick={() => removeDocument(doc.id)}
                                    className="p-1 rounded hover:bg-muted text-muted-foreground hover:text-foreground transition-colors"
                                >
                                    <X className="w-3.5 h-3.5" />
                                </button>
                            )}
                        </div>
                    ))}

                    {/* Summary + actions */}
                    <div className="flex items-center justify-between text-xs text-muted-foreground pt-1">
                        <span>
                            {documents.length} document{documents.length !== 1 && "s"} — {totalWords.toLocaleString()} words total
                        </span>
                        {!disabled && (
                            <button
                                onClick={clearAll}
                                className="hover:text-foreground transition-colors"
                            >
                                Clear all
                            </button>
                        )}
                    </div>
                </div>
            )}

            {/* Drop zone — always visible so you can keep adding */}
            {!disabled && (
                <div
                    className={cn(
                        "border-2 border-dashed rounded-lg text-center transition-colors cursor-pointer",
                        documents.length > 0 ? "p-4" : "p-8",
                        dragOver
                            ? "border-accent bg-accent/5"
                            : "border-border hover:border-muted-foreground",
                    )}
                    onDrop={handleDrop}
                    onDragOver={handleDragOver}
                    onDragLeave={handleDragLeave}
                    onClick={openFilePicker}
                >
                    {documents.length === 0 ? (
                        <>
                            <Upload className="w-8 h-8 mx-auto mb-2 text-muted-foreground" />
                            <p className="text-sm text-muted-foreground">
                                Drop text files here, or click to browse
                            </p>
                            <p className="text-xs text-muted-foreground mt-1">
                                .txt, .md, .csv — multiple files supported
                            </p>
                        </>
                    ) : (
                        <div className="flex items-center justify-center gap-2 text-sm text-muted-foreground">
                            <Plus className="w-4 h-4" />
                            Add more files
                        </div>
                    )}
                </div>
            )}

            {!disabled && (
                <button
                    className="text-sm text-muted-foreground hover:text-foreground underline"
                    onClick={() => setPasteMode(true)}
                >
                    Or paste text directly
                </button>
            )}
        </div>
    );
}
