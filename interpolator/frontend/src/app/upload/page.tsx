"use client";

import React, { useState, useEffect } from "react";
import Link from "next/link";
import { StepHeader } from "../components/StepHeader";

const BACKEND_URL =
  process.env.NEXT_PUBLIC_BACKEND_URL ?? "http://127.0.0.1:8000";

export default function UploadPage() {
  const [file, setFile] = useState<File | null>(null);
  const [status, setStatus] = useState<string | null>(null);
  const [response, setResponse] = useState<any | null>(null);
  const [isUploading, setIsUploading] = useState(false);

  // page fade-in animation
  const [mounted, setMounted] = useState(false);
  useEffect(() => {
    setMounted(true);
  }, []);

  function handleFileChange(e: React.ChangeEvent<HTMLInputElement>) {
    const f = e.target.files?.[0] ?? null;
    setFile(f);
    setStatus(null);
    setResponse(null);
  }

  async function handleSubmit(e: React.FormEvent) {
    e.preventDefault();

    if (!file) {
      setStatus("Please choose a dataset file first.");
      return;
    }

    const lower = file.name.toLowerCase();
    if (!lower.endsWith(".pkl") && !lower.endsWith(".npz")) {
      setStatus("Expected a .pkl file (or .npz for compatibility).");
      return;
    }

    const formData = new FormData();
    formData.append("file", file);

    setIsUploading(true);
    setStatus("Uploading…");

    try {
      const res = await fetch(`${BACKEND_URL}/upload`, {
        method: "POST",
        body: formData,
      });

      const json = await res.json().catch(() => null);

      if (!res.ok) {
        const msg =
          (json && (json.detail || json.error)) ||
          `Upload failed with status ${res.status}`;
        throw new Error(msg);
      }

      setResponse(json);
      setStatus("Upload successful ✅");
    } catch (err: any) {
      setStatus(err.message ?? "Upload failed");
      setResponse(null);
    } finally {
      setIsUploading(false);
    }
  }

  const mainClass =
    "min-h-screen flex flex-col items-center bg-slate-900 text-slate-100 px-4 py-8 " +
    "transition-all duration-300 ease-out transform " +
    (mounted ? "opacity-100 translate-y-0" : "opacity-0 translate-y-3");

  return (
    <main className={mainClass}>
      <div className="w-full max-w-2xl space-y-6">
        {/* Step instruction：currently Step 1 */}
        <StepHeader currentStep={1} />

        <h1 className="text-3xl font-semibold mt-4">Upload dataset</h1>

        <p className="text-sm text-slate-300">
          Choose a <code>.pkl</code> dataset (as clarified by the lecturer). For
          robustness, the backend also accepts <code>.npz</code> with the same
          keys.
        </p>

        <form
          onSubmit={handleSubmit}
          className="space-y-4 bg-slate-800 p-4 rounded-xl shadow"
        >
          {/* Custom file selection area */}
          <div className="flex flex-col gap-2">
            <span className="text-sm text-slate-200 font-medium">
              Dataset file (.pkl or .npz)
            </span>

            <div className="flex items-center gap-3">
              <label
                htmlFor="datasetFile"
                className="inline-flex items-center px-4 py-2 rounded-lg bg-slate-900 border border-slate-600 text-sm font-medium cursor-pointer hover:bg-slate-800"
              >
                Choose file
              </label>

              <span className="text-xs text-slate-300 truncate max-w-xs">
                {file
                  ? `${file.name} (${(file.size / 1024).toFixed(1)} kB)`
                  : "No file selected"}
              </span>
            </div>

            {/* True file input: Hidden but still clickable */}
            <input
              id="datasetFile"
              type="file"
              accept=".pkl,.npz"
              onChange={handleFileChange}
              className="hidden"
            />
          </div>

          <button
            type="submit"
            disabled={isUploading || !file}
            className="px-4 py-2 rounded-lg bg-emerald-500 disabled:bg-emerald-800 font-medium"
          >
            {isUploading ? "Uploading…" : "Upload"}
          </button>
        </form>

        {status && <p className="text-sm">{status}</p>}

        {response && (
          <>
            <div className="mt-4 bg-slate-800 p-4 rounded-xl text-sm">
              <h2 className="font-semibold mb-2">Server response</h2>
              <pre className="whitespace-pre-wrap break-words text-xs">
                {JSON.stringify(response, null, 2)}
              </pre>
            </div>

            <div className="mt-3 flex gap-3">
              <Link
                href="/train"
                className="px-3 py-2 rounded-lg bg-emerald-500 text-sm font-medium hover:bg-emerald-400"
              >
                Go to training
              </Link>
              <Link
                href="/"
                className="px-3 py-2 rounded-lg border border-slate-600 text-sm hover:bg-slate-800"
              >
                Back to home
              </Link>
            </div>
          </>
        )}
      </div>
    </main>
  );
}
