// src/app/layout.tsx
import type { Metadata } from "next";
import "./globals.css";
import Link from "next/link";

export const metadata: Metadata = {
  title: "cx272 C1 Interpolator",
  description: "5D regression interpolator coursework frontend",
};

export default function RootLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  return (
    <html lang="en">
      <body className="bg-slate-950 text-slate-50">
        {/* top navigator */}
        <header className="border-b border-slate-800 bg-slate-900/80">
          <div className="max-w-5xl mx-auto flex items-center justify-between px-6 py-3">
            <Link href="/" className="font-semibold">
              C1 Interpolator
            </Link>
            <nav className="flex gap-4 text-sm text-slate-300">
              <Link href="/" className="hover:text-emerald-400">
                Home
              </Link>
              <Link href="/upload" className="hover:text-emerald-400">
                Upload
              </Link>
              <Link href="/train" className="hover:text-emerald-400">
                Train
              </Link>
              <Link href="/predict" className="hover:text-emerald-400">
                Predict
              </Link>
            </nav>
          </div>
        </header>

        {/* page content */}
        <main className="min-h-[calc(100vh-56px)]">
          {children}
        </main>
      </body>
    </html>
  );
}
