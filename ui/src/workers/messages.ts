import type { Word2VecConfig, Word2VecModel, TrainingEventPairDebug } from "@word2vec/module";

/** Messages sent FROM main thread TO worker */
export type WorkerInMessage =
    | { type: "start"; text: string; config: Partial<Word2VecConfig> }
    | { type: "cancel" };

/** Messages sent FROM worker TO main thread */
export type WorkerOutMessage =
    | {
          type: "init";
          vocabSize: number;
          corpusTokens: number;
          rawTokens: number;
          config: Word2VecConfig;
      }
    | {
          type: "epoch";
          epoch: number;
          totalEpochs: number;
          pairs: number;
          avgLoss: number;
          learningRate: number;
          progress: number;
      }
    | {
          type: "debug:pair";
          data: TrainingEventPairDebug;
      }
    | {
          type: "done";
          model: Word2VecModel;
      }
    | {
          type: "error";
          message: string;
      };
