import { tokenize, countWords, train } from "@word2vec/module";
import type { WorkerInMessage, WorkerOutMessage } from "./messages.ts";

let cancelled = false;

function post(msg: WorkerOutMessage) {
    self.postMessage(msg);
}

self.onmessage = (e: MessageEvent<WorkerInMessage>) => {
    const msg = e.data;

    if (msg.type === "cancel") {
        cancelled = true;
        return;
    }

    if (msg.type === "start") {
        cancelled = false;

        try {
            const tokens = tokenize(msg.text);
            const wordCounts = countWords(tokens);

            // Always enable debug for interactive training
            const config = { ...msg.config, debug: true };
            const gen = train(tokens, wordCounts, config);

            let pairBatchCount = 0;
            const PAIR_BATCH_SIZE = 50; // Send every Nth debug:pair to avoid flooding

            for (const event of gen) {
                if (cancelled) return;

                switch (event.type) {
                    case "init":
                        post({
                            type: "init",
                            vocabSize: event.vocabSize,
                            corpusTokens: event.corpusTokens,
                            rawTokens: event.rawTokens,
                            config: event.config,
                        });
                        break;

                    case "epoch":
                        post({
                            type: "epoch",
                            epoch: event.epoch,
                            totalEpochs: event.totalEpochs,
                            pairs: event.pairs,
                            avgLoss: event.avgLoss,
                            learningRate: event.learningRate,
                            progress: event.progress,
                        });
                        break;

                    case "debug:pair":
                        pairBatchCount++;
                        if (pairBatchCount % PAIR_BATCH_SIZE === 0) {
                            post({ type: "debug:pair", data: event });
                        }
                        break;

                    case "done":
                        post({ type: "done", model: event.model });
                        break;
                }
            }
        } catch (err) {
            post({
                type: "error",
                message: err instanceof Error ? err.message : String(err),
            });
        }
    }
};
