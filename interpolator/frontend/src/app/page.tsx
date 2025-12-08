// src/app/page.tsx
"use client";

import Link from "next/link";

export default function Home() {
  return (
    <main className="min-h-screen bg-slate-950 text-slate-50">
      <div className="max-w-4xl mx-auto px-6 py-12 flex flex-col gap-8">
        <header className="space-y-2">
          <h1 className="text-4xl font-bold">C1 Interpolator</h1>
          <p className="text-slate-300 max-w-2xl">
            Simple interface for a 5D regression model. Upload the dataset,
            train a small MLP on CPU, and make predictions for new 5D inputs.
          </p>
        </header>

        <section className="grid gap-4 md:grid-cols-3">
          {/* Upload card */}
          <Link
            href="/upload"
            className="group rounded-2xl bg-slate-900 border border-slate-800 p-5 flex flex-col justify-between hover:border-emerald-500 hover:bg-slate-900/80 transition"
          >
            <div className="space-y-2">
              <h2 className="text-lg font-semibold">Upload</h2>
              <p className="text-sm text-slate-300">
                Upload a <code>.pkl</code> dataset with{" "}
                <code>X (N,5)</code> and <code>y (N,)</code>.
              </p>
            </div>
            <span className="mt-4 text-sm text-emerald-400 group-hover:underline">
              Go to upload →
            </span>
          </Link>

          {/* Train card */}
          <Link
            href="/train"
            className="group rounded-2xl bg-slate-900 border border-slate-800 p-5 flex flex-col justify-between hover:border-emerald-500 hover:bg-slate-900/80 transition"
          >
            <div className="space-y-2">
              <h2 className="text-lg font-semibold">Train</h2>
              <p className="text-sm text-slate-300">
                Configure hidden layers, learning rate, epochs, and train the
                MLP on the uploaded dataset.
              </p>
            </div>
            <span className="mt-4 text-sm text-emerald-400 group-hover:underline">
              Go to train →
            </span>
          </Link>

          {/* Predict card */}
          <Link
            href="/predict"
            className="group rounded-2xl bg-slate-900 border border-slate-800 p-5 flex flex-col justify-between hover:border-emerald-500 hover:bg-slate-900/80 transition"
          >
            <div className="space-y-2">
              <h2 className="text-lg font-semibold">Predict</h2>
              <p className="text-sm text-slate-300">
                Enter 5D input vectors and obtain model predictions once
                training is complete.
              </p>
            </div>
            <span className="mt-4 text-sm text-emerald-400 group-hover:underline">
              Go to predict →
            </span>
          </Link>
        </section>

        <footer className="mt-4 text-xs text-slate-500">
          Backend: <code>FastAPI</code> at{" "}
          <code>http://127.0.0.1:8000</code> · Frontend:{" "}
          <code>Next.js</code> + <code>Tailwind</code>
        </footer>
      </div>
    </main>
  );
}
