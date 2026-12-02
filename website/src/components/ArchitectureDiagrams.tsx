import { useState, useEffect } from "react";
import diagramOverview from "@/assets/benchy-diagram-overview.svg";
import diagramOverviewDark from "@/assets/benchy-diagram-overview-dark.svg";
import diagramContract from "@/assets/benchy-diagram-contract.svg";
import diagramContractDark from "@/assets/benchy-diagram-contract-dark.svg";

const diagrams = [
  { id: 1, src: diagramOverview, srcDark: diagramOverviewDark, label: "Overview", caption: "The authoring and execution path" },
  { id: 2, src: diagramContract, srcDark: diagramContractDark, label: "The contract", caption: "B = (P, S, D), R = (B, AI) — the benchmark is separate from the AI-system" },
];

const ArchitectureDiagrams = () => {
  const [activeTab, setActiveTab] = useState(0);
  const [isDark, setIsDark] = useState(() => document.documentElement.classList.contains("dark"));
  // Listen for theme changes
  useEffect(() => {
    const observer = new MutationObserver((mutations) => {
      mutations.forEach((mutation) => {
        if (mutation.attributeName === "class") {
          setIsDark(document.documentElement.classList.contains("dark"));
        }
      });
    });

    observer.observe(document.documentElement, { attributes: true });
    return () => observer.disconnect();
  }, []);

  // Preload all diagrams on mount (both light and dark)
  useEffect(() => {
    diagrams.forEach((diagram) => {
      const imgLight = new Image();
      imgLight.src = diagram.src;
      const imgDark = new Image();
      imgDark.src = diagram.srcDark;
    });
  }, []);

  return (
    <div className="space-y-6">
      {/* Pill-style tabs */}
      <div className="flex justify-center gap-2" role="tablist" aria-label="Architecture diagrams">
        {diagrams.map((diagram, index) => (
          <button
            key={diagram.id}
            id={`architecture-tab-${diagram.id}`}
            role="tab"
            aria-selected={index === activeTab}
            aria-controls={`architecture-panel-${diagram.id}`}
            tabIndex={index === activeTab ? 0 : -1}
            onClick={() => setActiveTab(index)}
            onKeyDown={event => {
              const last = diagrams.length - 1;
              const next = event.key === "Home" ? 0 : event.key === "End" ? last
                : event.key === "ArrowRight" ? (index + 1) % diagrams.length
                : event.key === "ArrowLeft" ? (index + last) % diagrams.length : null;
              if (next === null) return;
              event.preventDefault();
              setActiveTab(next);
              event.currentTarget.parentElement?.querySelectorAll<HTMLButtonElement>("[role=tab]")[next]?.focus();
            }}
            className={`min-h-11 rounded-full px-5 py-2 font-mono text-sm motion-safe:transition-colors ${
              activeTab === index
                ? "bg-primary text-primary-foreground shadow-md"
                : "bg-muted text-muted-foreground hover:bg-muted/80 hover:text-foreground"
            }`}
          >
            {diagram.label}
          </button>
        ))}
      </div>

      {diagrams.map((diagram, index) => (
        <div key={diagram.id} id={`architecture-panel-${diagram.id}`} role="tabpanel"
          aria-labelledby={`architecture-tab-${diagram.id}`} tabIndex={0} hidden={index !== activeTab} className="p-4">
          <div className="flex justify-center">
            <img src={isDark ? diagram.srcDark : diagram.src} alt={`Benchy architecture - ${diagram.label}`}
              className="h-auto max-h-[65vh] w-auto max-w-full" />
          </div>
          <p className="mt-6 text-center text-sm text-muted-foreground">{diagram.caption}</p>
        </div>
      ))}
    </div>
  );
};

export default ArchitectureDiagrams;
