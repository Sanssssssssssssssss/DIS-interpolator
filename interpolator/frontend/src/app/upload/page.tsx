"use client";

import React, { useState } from "react";
import Link from "next/link";

const BACKEND_URL =
  process.env.NEXT_PUBLIC_BACKEND_URL ?? "http://127.0.0.1:8000";

export default function UploadPage() {
  const [file, setFile] = useState<File | null>(null);
  const [status, setStatus] = useState<string | null>(null);
  const [response, setResponse] = useState<any | null>(null);
  const [isUploading, setIsUploading] = useState(false);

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

  return (
    <main className="min-h-screen flex flex-col items-center bg-slate-900 text-slate-100 px-4 py-8">
      <div className="w-full max-w-2xl space-y-6">
        <h1 className="text-3xl font-semibold">Upload dataset</h1>

        <p className="text-sm text-slate-300">
          Choose a <code>.pkl</code> dataset (as clarified by the lecturer). For
          robustness, the backend also accepts <code>.npz</code> with the same
          keys.
        </p>

        <form
          onSubmit={handleSubmit}
          className="space-y-4 bg-slate-800 p-4 rounded-xl shadow"
        >
          <input
            type="file"
            accept=".pkl,.npz"
            onChange={handleFileChange}
            className="block w-full text-sm text-slate-100"
          />

          {file && (
            <p className="text-xs text-slate-300">
              Selected:{" "}
              <span className="font-mono">{file.name}</span> (
              {(file.size / 1024).toFixed(1)} kB)
            </p>
          )}

          <button
            type="submit"
            // disabled={isUploading || !file}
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
