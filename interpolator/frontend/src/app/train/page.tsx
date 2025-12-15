// src/app/train/page.tsx
"use client";

import React, { useState, useEffect, FormEvent } from "react";
import Link from "next/link";
import { StepHeader } from "../components/StepHeader";

type TrainConfig = {
  hidden_dims: number[];
  learning_rate: number;
  max_epochs: number;
  batch_size: number;
  weight_decay: number;
};

type TrainResponse = {
  status: string;
  n_samples: number;
  n_train: number;
  n_val: number;
  n_test: number;
  train_rmse: number;
  val_rmse: number;
  config: TrainConfig;
};

const DEFAULT_CONFIG: TrainConfig = {
  hidden_dims: [64, 32, 16],
  learning_rate: 1e-3,
  max_epochs: 100,
  batch_size: 128,
  weight_decay: 0.0,
};

const BACKEND_URL =
  process.env.NEXT_PUBLIC_BACKEND_URL ?? "http://127.0.0.1:8000";

export default function TrainPage() {
  const [hiddenDimsText, setHiddenDimsText] = useState("64,32,16");
  const [learningRate, setLearningRate] = useState(DEFAULT_CONFIG.learning_rate);
  const [maxEpochs, setMaxEpochs] = useState(DEFAULT_CONFIG.max_epochs);
  const [batchSize, setBatchSize] = useState(DEFAULT_CONFIG.batch_size);
  const [weightDecay, setWeightDecay] = useState(DEFAULT_CONFIG.weight_decay);

  const [isTraining, setIsTraining] = useState(false);
  const [message, setMessage] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [response, setResponse] = useState<TrainResponse | null>(null);

  // page fade-in
  const [mounted, setMounted] = useState(false);
  useEffect(() => {
    setMounted(true);
  }, []);

  const handleSubmit = async (e: FormEvent) => {
    e.preventDefault();

    setIsTraining(true);
    setMessage(null);
    setError(null);
    setResponse(null);

    // parse "64,32,16" -> [64, 32, 16]
    let hiddenDims: number[];
    try {
      hiddenDims = hiddenDimsText
        .split(",")
        .map((s) => s.trim())
        .filter((s) => s.length > 0)
        .map((s) => parseInt(s, 10));

      if (!hiddenDims.length || hiddenDims.some((n) => Number.isNaN(n))) {
        throw new Error();
      }
    } catch {
      setIsTraining(false);
      setError("Hidden dims must be a comma-separated list of integers.");
      return;
    }

    try {
      const payload: TrainConfig = {
        hidden_dims: hiddenDims,
        learning_rate: learningRate,
        max_epochs: maxEpochs,
        batch_size: batchSize,
        weight_decay: weightDecay,
      };

      const res = await fetch(`${BACKEND_URL}/train`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });

      if (!res.ok) {
        const text = await res.text();
        throw new Error(
          `Server responded with ${res.status}: ${text || res.statusText}`
        );
      }

      const data = (await res.json()) as TrainResponse;
      setResponse(data);
      setMessage("Training completed ✅");
    } catch (err: any) {
      console.error(err);
      setError(err.message ?? "Failed to train model.");
    } finally {
      setIsTraining(false);
    }
  };

  const mainClass =
    "min-h-screen bg-slate-950 text-slate-50 transition-all duration-300 ease-out transform " +
    (mounted ? "opacity-100 translate-y-0" : "opacity-0 translate-y-3");

  return (
    <main className={mainClass}>
      <div className="max-w-4xl mx-auto px-6 py-10">
        {/* 步骤条：Step 2 */}
        <StepHeader currentStep={2} />

        <h1 className="text-4xl font-bold mb-2 mt-4">Train model</h1>
        <p className="text-slate-300 mb-8">
          Configure the MLP hyperparameters and start training on the uploaded
          5D dataset.
        </p>

        <form
          onSubmit={handleSubmit}
          className="bg-slate-900 rounded-2xl p-6 space-y-4 shadow-lg border border-slate-800"
        >
          <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
            <label className="flex flex-col gap-1 text-sm">
              <span className="text-slate-200 font-medium">
                Hidden layer sizes
              </span>
              <input
                type="text"
                value={hiddenDimsText}
                onChange={(e) => setHiddenDimsText(e.target.value)}
                className="rounded-lg bg-slate-800 px-3 py-2 text-sm outline-none ring-1 ring-slate-700 focus:ring-emerald-500"
                placeholder="e.g. 64,32,16"
              />
              <span className="text-xs text-slate-400">
                Comma-separated list of integers.
              </span>
            </label>

            <label className="flex flex-col gap-1 text-sm">
              <span className="text-slate-200 font-medium">Learning rate</span>
              <input
                type="number"
                step="0.0001"
                value={learningRate}
                onChange={(e) => setLearningRate(parseFloat(e.target.value))}
                className="rounded-lg bg-slate-800 px-3 py-2 text-sm outline-none ring-1 ring-slate-700 focus:ring-emerald-500"
              />
            </label>

            <label className="flex flex-col gap-1 text-sm">
              <span className="text-slate-200 font-medium">Max epochs</span>
              <input
                type="number"
                value={maxEpochs}
                onChange={(e) => setMaxEpochs(parseInt(e.target.value, 10))}
                className="rounded-lg bg-slate-800 px-3 py-2 text-sm outline-none ring-1 ring-slate-700 focus:ring-emerald-500"
              />
            </label>

            <label className="flex flex-col gap-1 text-sm">
              <span className="text-slate-200 font-medium">Batch size</span>
              <input
                type="number"
                value={batchSize}
                onChange={(e) => setBatchSize(parseInt(e.target.value, 10))}
                className="rounded-lg bg-slate-800 px-3 py-2 text-sm outline-none ring-1 ring-slate-700 focus:ring-emerald-500"
              />
            </label>

            <label className="flex flex-col gap-1 text-sm">
              <span className="text-slate-200 font-medium">Weight decay</span>
              <input
                type="number"
                step="0.0001"
                value={weightDecay}
                onChange={(e) => setWeightDecay(parseFloat(e.target.value))}
                className="rounded-lg bg-slate-800 px-3 py-2 text-sm outline-none ring-1 ring-slate-700 focus:ring-emerald-500"
              />
            </label>
          </div>

          <button
            type="submit"
            className="mt-4 inline-flex items-center justify-center px-4 py-2 rounded-lg bg-emerald-500 font-medium disabled:bg-emerald-800"
            disabled={isTraining}
          >
            {isTraining ? "Training…" : "Start training"}
          </button>
        </form>

        <div className="mt-6 space-y-3">
          {message && (
            <p className="text-sm text-emerald-400 font-medium">{message}</p>
          )}
          {error && (
            <p className="text-sm text-red-400 font-medium">Error: {error}</p>
          )}

          {response && (
            <div className="mt-2 bg-slate-900 border border-slate-800 rounded-2xl p-4">
              <h2 className="text-lg font-semibold mb-2">Training summary</h2>
              <p className="text-sm text-slate-300 mb-2">
                Samples: {response.n_samples} (train {response.n_train}, val{" "}
                {response.n_val}, test {response.n_test})
              </p>
              <p className="text-sm text-slate-300 mb-2">
                Train RMSE:{" "}
                <span className="font-mono">
                  {response.train_rmse.toFixed(6)}
                </span>{" "}
                · Val RMSE:{" "}
                <span className="font-mono">
                  {response.val_rmse.toFixed(6)}
                </span>
              </p>

              <details className="mt-3">
                <summary className="cursor-pointer text-sm text-slate-300">
                  Raw server response
                </summary>
                <pre className="mt-2 text-xs bg-slate-950 rounded-lg p-3 overflow-x-auto">
                  {JSON.stringify(response, null, 2)}
                </pre>
              </details>

              <div className="mt-3 flex gap-3">
                <Link
                  href="/predict"
                  className="px-3 py-2 rounded-lg bg-emerald-500 text-sm font-medium hover:bg-emerald-400"
                >
                  Go to predict
                </Link>
                <Link
                  href="/"
                  className="px-3 py-2 rounded-lg border border-slate-600 text-sm hover:bg-slate-800"
                >
                  Back to home
                </Link>
              </div>
            </div>
          )}
        </div>
      </div>
    </main>
  );
}
