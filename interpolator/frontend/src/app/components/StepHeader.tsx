// src/app/components/StepHeader.tsx
"use client";

import { motion } from "framer-motion";
import Link from "next/link";

const steps = [
  { id: 1, label: "Upload", href: "/upload" },
  { id: 2, label: "Train", href: "/train" },
  { id: 3, label: "Predict", href: "/predict" },
];

function StepDot({
  active,
  completed,
}: {
  active: boolean;
  completed: boolean;
}) {
  const base =
    "flex items-center justify-center h-6 w-6 rounded-full text-xs font-semibold";
  if (active) {
    return (
      <motion.div
        className={`${base} bg-emerald-500 text-slate-950 shadow`}
        layoutId="step-dot"
        transition={{ type: "spring", stiffness: 400, damping: 25 }}
      >
        ◉
      </motion.div>
    );
  }
  if (completed) {
    return (
      <div className={`${base} bg-emerald-900 text-emerald-200 border border-emerald-500/60`}>
        ✓
      </div>
    );
  }
  return (
    <div className={`${base} bg-slate-800 text-slate-400 border border-slate-600`}>
      •
    </div>
  );
}

export function StepHeader({ currentStep }: { currentStep: number }) {
  return (
    <motion.div
      className="mb-6 rounded-2xl bg-slate-900 border border-slate-800 px-4 py-3"
      initial={{ opacity: 0, y: -10 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.25 }}
    >
      <p className="text-xs text-slate-400 mb-2">
        Step {currentStep} · {steps[currentStep - 1]?.label}
      </p>

      <div className="flex items-center gap-4 text-xs text-slate-300">
        {steps.map((step, idx) => {
          const completed = step.id < currentStep;
          const active = step.id === currentStep;
          const showLine = idx < steps.length - 1;

          return (
            <div key={step.id} className="flex items-center gap-2 flex-1">
              <Link href={step.href} className="flex items-center gap-2">
                <StepDot active={active} completed={completed} />
                <span
                  className={
                    active
                      ? "font-semibold text-emerald-300"
                      : completed
                      ? "text-slate-200"
                      : "text-slate-400"
                  }
                >
                  {step.label}
                </span>
              </Link>
              {showLine && (
                <div className="h-px flex-1 bg-gradient-to-r from-slate-700 to-slate-800" />
              )}
            </div>
          );
        })}
      </div>
    </motion.div>
  );
}
