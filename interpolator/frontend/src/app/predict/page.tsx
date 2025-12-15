"use client";

import React, { useState, useEffect } from "react";
import Link from "next/link";
import { StepHeader } from "../components/StepHeader";

const BACKEND_URL =
  process.env.NEXT_PUBLIC_BACKEND_URL ?? "http://127.0.0.1:8000";

// A 5-dimensional input stored as a string (for convenient form control)
type InputRow = [string, string, string, string, string];

function emptyRow(): InputRow {
  return ["", "", "", "", ""];
}

export default function PredictPage() {
  const [rows, setRows] = useState<InputRow[]>([emptyRow()]);
  const [status, setStatus] = useState<string | null>(null);
  const [isLoading, setIsLoading] = useState(false);
  const [predictions, setPredictions] = useState<number[] | null>(null);
  const [rawResponse, setRawResponse] = useState<any | null>(null);

  // page fade-in animation
  const [mounted, setMounted] = useState(false);
  useEffect(() => {
    setMounted(true);
  }, []);

  function handleChange(rowIdx: number, colIdx: number, value: string): void {
    setRows((prev) => {
      const copy = prev.map((r) => [...r]) as InputRow[];
      copy[rowIdx][colIdx] = value;
      return copy;
    });
    setStatus(null);
    setPredictions(null);
    setRawResponse(null);
  }

  function handleAddRow(): void {
    setRows((prev) => [...prev, emptyRow()]);
  }

  function handleRemoveRow(index: number): void {
    setRows((prev) =>
      prev.length > 1 ? prev.filter((_, i) => i !== index) : prev
    );
  }

  async function handleSubmit(e: React.FormEvent) {
    e.preventDefault();

    // transfor string to number[][]
    const parsed: number[][] = [];

    for (const row of rows) {
      // If the entire line is empty, skip it.
      if (row.every((v) => v.trim() === "")) {
        continue;
      }

      const nums = row.map((v) => Number(v));
      if (nums.some((n) => Number.isNaN(n))) {
        setStatus("All 5 inputs in each non-empty row must be valid numbers.");
        setPredictions(null);
        setRawResponse(null);
        return;
      }
      parsed.push(nums);
    }

    if (parsed.length === 0) {
      setStatus("Please enter at least one 5D input vector.");
      setPredictions(null);
      setRawResponse(null);
      return;
    }

    setIsLoading(true);
    setStatus("Requesting predictions…");
    setPredictions(null);
    setRawResponse(null);

    try {
      const res = await fetch(`${BACKEND_URL}/predict`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
        },
        body: JSON.stringify({ inputs: parsed }),
      });

      const json = await res.json().catch(() => null);

      if (!res.ok) {
        const msg =
          (json && (json.detail || json.error)) ||
          `Prediction failed with status ${res.status}`;
        throw new Error(msg);
      }

      setRawResponse(json);
      setPredictions(json.predictions ?? null);
      setStatus("Prediction completed ✅");
    } catch (err: any) {
      setStatus(err.message ?? "Prediction failed");
      setPredictions(null);
      setRawResponse(null);
    } finally {
      setIsLoading(false);
    }
  }

  const mainClass =
    "min-h-screen flex flex-col items-center bg-slate-900 text-slate-100 px-4 py-8 " +
    "transition-all duration-300 ease-out transform " +
    (mounted ? "opacity-100 translate-y-0" : "opacity-0 translate-y-3");

  return (
    <main className={mainClass}>
      <div className="w-full max-w-3xl space-y-6">
        {/* Step instruction：current Step 3 */}
        <StepHeader currentStep={3} />

        {/* Top Header and Description */}
        <header className="space-y-2 mt-4">
          <h1 className="text-3xl font-semibold">Make predictions</h1>
          <p className="text-sm text-slate-300">
            Enter one or more 5D input vectors. Each row corresponds to a
            vector <code>(x₁, x₂, x₃, x₄, x₅)</code>. The backend will return
            one prediction per row using the model trained via <code>/train</code>.
          </p>
        </header>

        {/* Form */}
        <form
          onSubmit={handleSubmit}
          className="space-y-4 bg-slate-800 p-4 rounded-xl shadow"
        >
          <div className="space-y-3">
            {rows.map((row, rowIdx) => (
              <div
                key={rowIdx}
                className="flex flex-col gap-2 rounded-lg bg-slate-900/40 p-3"
              >
                <div className="flex items-center justify-between">
                  <span className="text-xs text-slate-400">
                    Input vector #{rowIdx + 1}
                  </span>
                  {rows.length > 1 && (
                    <button
                      type="button"
                      onClick={() => handleRemoveRow(rowIdx)}
                      className="text-xs text-rose-400 hover:text-rose-300"
                    >
                      Remove
                    </button>
                  )}
                </div>

                <div className="grid grid-cols-1 gap-2 md:grid-cols-5">
                  {row.map((value, colIdx) => (
                    <input
                      key={colIdx}
                      type="number"
                      step="any"
                      value={value}
                      onChange={(e) =>
                        handleChange(rowIdx, colIdx, e.target.value)
                      }
                      className="w-full rounded-md border border-slate-700 bg-slate-900 px-2 py-1 text-sm focus:border-emerald-500 focus:outline-none"
                      placeholder={`x${colIdx + 1}`}
                    />
                  ))}
                </div>
              </div>
            ))}
          </div>

          <div className="flex flex-wrap gap-3">
            <button
              type="button"
              onClick={handleAddRow}
              className="px-3 py-2 rounded-lg border border-slate-500 text-sm hover:bg-slate-700"
            >
              + Add another vector
            </button>

            <button
              type="submit"
              className="px-4 py-2 rounded-lg bg-emerald-500 font-medium text-sm hover:bg-emerald-400 disabled:bg-emerald-800"
              disabled={isLoading}
            >
              {isLoading ? "Predicting…" : "Run prediction"}
            </button>
          </div>
        </form>

        {/* Status Prompt */}
        {status && <p className="text-sm">{status}</p>}

        {/* Result: Display each input row and its corresponding predicted value. */}
        {predictions && predictions.length > 0 && (
          <section className="mt-4 bg-slate-800 p-4 rounded-xl text-sm space-y-3">
            <h2 className="font-semibold mb-1">Prediction results</h2>
            <p className="text-xs text-slate-300">
              {`Got ${predictions.length} prediction${
                predictions.length > 1 ? "s" : ""
              } from the backend.`}
            </p>

            <div className="overflow-x-auto">
              <table className="w-full text-xs border-collapse">
                <thead>
                  <tr className="border-b border-slate-700">
                    <th className="py-1 pr-2 text-left text-slate-300">#</th>
                    <th className="py-1 px-2 text-left text-slate-300">
                      Input vector (x₁,…,x₅)
                    </th>
                    <th className="py-1 pl-2 text-left text-slate-300">
                      Prediction
                    </th>
                  </tr>
                </thead>
                <tbody>
                  {predictions.map((y, i) => (
                    <tr key={i} className="border-b border-slate-800">
                      <td className="py-1 pr-2 text-slate-400">{i + 1}</td>
                      <td className="py-1 px-2 font-mono text-slate-100">
                        {rows[i]
                          .map((v) =>
                            v.trim() === "" ? "·" : Number(v).toFixed(3)
                          )
                          .join(", ")}
                      </td>
                      <td className="py-1 pl-2 font-mono text-emerald-300">
                        {y.toFixed(4)}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>
        )}

        {/* Raw JSON response can be collapsed to resemble a raw server response） */}
        {rawResponse && (
          <details className="mt-2 bg-slate-800 p-3 rounded-xl text-xs">
            <summary className="cursor-pointer font-medium">
              Raw server response
            </summary>
            <pre className="mt-2 whitespace-pre-wrap break-words">
              {JSON.stringify(rawResponse, null, 2)}
            </pre>
          </details>
        )}

        {/* bottom navigations */}
        <div className="mt-6 flex flex-wrap gap-3">
          <Link
            href="/train"
            className="px-3 py-2 rounded-lg bg-slate-700 text-sm hover:bg-slate-600"
          >
            Back to training
          </Link>
          <Link
            href="/"
            className="px-3 py-2 rounded-lg border border-slate-600 text-sm hover:bg-slate-800"
          >
            Back to home
          </Link>
        </div>
      </div>
    </main>
  );
}
