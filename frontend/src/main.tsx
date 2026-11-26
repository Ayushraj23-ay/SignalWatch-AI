import { StrictMode, useEffect, useState } from "react";
import { createRoot } from "react-dom/client";
import { api } from "./api/client";
import { AlertsPage } from "./pages/AlertsPage";
import { ClustersPage } from "./pages/ClustersPage";
import { DatasetsPage } from "./pages/DatasetsPage";
import { EvaluationPage } from "./pages/EvaluationPage";
import { RunsPage } from "./pages/RunsPage";
import "./styles.css";

// Minimal hash router: #/page?key=value (no extra dependency).
function parseHash() {
  const [path, query] = (window.location.hash.slice(1) || "/datasets").split("?");
  const params = new URLSearchParams(query);
  const num = (k: string) => (params.get(k) ? Number(params.get(k)) : undefined);
  return { path, run: num("run"), alert: num("alert"), dataset: num("dataset") };
}

const NAV = [
  ["/datasets", "Data"], ["/runs", "Runs"], ["/clusters", "Clusters"], ["/alerts", "Alerts"], ["/evaluation", "Evaluation"],
] as const;

function App() {
  const [route, setRoute] = useState(parseHash());
  const [healthy, setHealthy] = useState<boolean | null>(null);
  useEffect(() => {
    const on = () => setRoute(parseHash());
    window.addEventListener("hashchange", on);
    api.health().then(() => setHealthy(true)).catch(() => setHealthy(false));
    return () => window.removeEventListener("hashchange", on);
  }, []);
  const go = (h: string) => { window.location.hash = h; };

  return (
    <>
      <header>
        <h1>SignalWatch <span>AI</span></h1>
        <nav aria-label="Main">
          {NAV.map(([p, label]) => (
            <a key={p} href={`#${p}`} aria-current={route.path === p ? "page" : undefined}>{label}</a>
          ))}
        </nav>
        <span className={`health ${healthy ? "up" : "down"}`} title="API health">{healthy === null ? "…" : healthy ? "API online" : "API offline"}</span>
      </header>
      <main>
        {route.path === "/runs" ? <RunsPage key={route.dataset} datasetId={route.dataset} go={go} />
          : route.path === "/clusters" ? <ClustersPage key={route.run} runId={route.run} go={go} />
          : route.path === "/alerts" ? <AlertsPage key={route.run} runId={route.run} alertId={route.alert} go={go} />
          : route.path === "/evaluation" ? <EvaluationPage />
          : <DatasetsPage go={go} />}
      </main>
      <footer className="muted small">Alerts are candidates for human investigation. SignalWatch does not determine root causes.</footer>
    </>
  );
}

createRoot(document.getElementById("root")!).render(<StrictMode><App /></StrictMode>);
