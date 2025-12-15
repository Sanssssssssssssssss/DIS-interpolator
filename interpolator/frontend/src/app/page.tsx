"use client";

import Link from "next/link";
import { useEffect, useState } from "react";

const BACKEND_URL =
  process.env.NEXT_PUBLIC_BACKEND_URL ?? "http://127.0.0.1:8000";

type HealthStatus = {
  ok: boolean;
  has_dataset: boolean;
  has_model: boolean;
};

function StatusPill({ label, value }: { label: string; value: string }) {
  return (
    <span className="inline-flex items-center gap-1 rounded-full bg-slate-900/80 px-3 py-1 text-xs text-slate-100 border border-slate-700">
      <span className="text-slate-400">{label}:</span>
      <span className="font-semibold">{value}</span>
    </span>
  );
}

export default function Home() {
  const [health, setHealth] = useState<HealthStatus | null>(null);

  useEffect(() => {
    async function fetchHealth() {
      try {
        const res = await fetch(`${BACKEND_URL}/health`);
        if (!res.ok) return;
        const json = await res.json();
        setHealth({
          ok: Boolean(json.ok ?? json.status === "ok"),
          has_dataset: Boolean(json.has_dataset ?? json.dataset_available),
          has_model: Boolean(json.has_model ?? json.model_available),
        });
      } catch {
        // 静默失败，保持 null
      }
    }
    fetchHealth();
  }, []);

  const statusLabel = health?.ok ? "ok" : "unknown";
  const datasetLabel =
    health == null ? "unknown" : health.has_dataset ? "Yes" : "No";
  const modelLabel =
    health == null ? "unknown" : health.has_model ? "Yes" : "No";

  return (
    <main className="min-h-screen bg-slate-950 text-slate-50">
      <div className="max-w-5xl mx-auto px-6 py-10 space-y-8">
        {/* 顶部两块：左规则说明 + 右状态卡片（md 以上左右并排） */}
        <div className="grid gap-6 md:grid-cols-2 items-stretch">
          {/* 左：How this tool works（手机端先显示） */}
          <section className="order-1 md:order-1 rounded-3xl bg-slate-900/90 border border-slate-800 p-6 md:p-7 space-y-3 shadow-lg">
            <h2 className="text-xl font-semibold mb-2">How this tool works</h2>
            <ol className="list-decimal list-inside text-sm text-slate-300 space-y-1">
              <li>
                Upload a 5D dataset in <code>.pkl</code> format.
              </li>
              <li>Configure hyperparameters and train the model.</li>
              <li>
                Use the trained model to generate predictions for new 5D inputs.
              </li>
            </ol>
            <p className="mt-3 text-xs text-slate-400">
              You can quickly navigate using the cards below. The status chips
              on the right show whether a dataset and model are currently
              available.
            </p>
          </section>

          {/* 右：标题 + 状态（手机端排在下面） */}
          <section className="order-2 md:order-2 rounded-3xl bg-slate-900/90 border border-slate-800 p-6 md:p-8 space-y-6 shadow-lg">
            <span className="inline-flex items-center gap-2 rounded-full bg-emerald-900/40 px-3 py-1 text-xs font-medium text-emerald-300">
              <span className="h-2 w-2 rounded-full bg-emerald-400" />
              5D regression pipeline
            </span>

            <div className="space-y-3">
              <h1 className="text-3xl md:text-4xl font-bold tracking-tight">
                cx272 C1 Interpolator
              </h1>
              <p className="text-slate-300 max-w-xl">
                From dataset to prediction in one place. Upload a 5D regression
                dataset, train a neural network model, and make predictions
                through a clean, unified interface.
              </p>
            </div>

            <div className="flex flex-wrap gap-3 text-xs md:text-sm">
              <StatusPill label="Status" value={statusLabel} />
              <StatusPill label="Dataset uploaded" value={datasetLabel} />
              <StatusPill label="Model trained" value={modelLabel} />
            </div>
          </section>
        </div>

        {/* 下方三张卡片：Upload / Train / Predict */}
        <section className="grid gap-4 md:grid-cols-3 mt-4">
          <Link
            href="/upload"
            className="group rounded-2xl bg-slate-900 border border-slate-800 p-5 flex flex-col justify-between hover:border-emerald-500 hover:bg-slate-900/80 transition"
          >
            <div className="space-y-2">
              <p className="text-xs text-emerald-300 font-medium">
                Step 1 · Data
              </p>
              <h2 className="text-lg font-semibold">Upload dataset</h2>
              <p className="text-sm text-slate-300">
                Upload a <code>.pkl</code> dataset with <code>X (N,5)</code> and{" "}
                <code>y (N,)</code>.
              </p>
            </div>
            <span className="mt-4 text-sm text-emerald-400 group-hover:underline">
              Go to upload →
            </span>
          </Link>

          <Link
            href="/train"
            className="group rounded-2xl bg-slate-900 border border-slate-800 p-5 flex flex-col justify-between hover:border-emerald-500 hover:bg-slate-900/80 transition"
          >
            <div className="space-y-2">
              <p className="text-xs text-emerald-300 font-medium">
                Step 2 · Model
              </p>
              <h2 className="text-lg font-semibold">Train model</h2>
              <p className="text-sm text-slate-300">
                Configure hidden layers, learning rate and data splits, then
                train the MLP.
              </p>
            </div>
            <span className="mt-4 text-sm text-emerald-400 group-hover:underline">
              Go to training →
            </span>
          </Link>

          <Link
            href="/predict"
            className="group rounded-2xl bg-slate-900 border border-slate-800 p-5 flex flex-col justify-between hover:border-emerald-500 hover:bg-slate-900/80 transition"
          >
            <div className="space-y-2">
              <p className="text-xs text-emerald-300 font-medium">
                Step 3 · Inference
              </p>
              <h2 className="text-lg font-semibold">Make predictions</h2>
              <p className="text-sm text-slate-300">
                Enter new 5D inputs and obtain predictions from the trained
                model.
              </p>
            </div>
            <span className="mt-4 text-sm text-emerald-400 group-hover:underline">
              Go to predict →
            </span>
          </Link>
        </section>
      </div>
    </main>
  );
}
