import React from 'react';
import { CheckCircle2, AlertTriangle, XCircle, ArrowRight } from 'lucide-react';
import { LifecycleData, LifecycleStage } from '../types/mlops';

interface LifecycleViewProps {
  data: LifecycleData | null;
  loading: boolean;
  onSelectTab: (tab: string) => void;
}

const BADGE: Record<LifecycleStage['status'], [string, string, React.ReactNode]> = {
  ok: ['badge-success', 'in place', <CheckCircle2 size={12} />],
  partial: ['badge-warning', 'partial', <AlertTriangle size={12} />],
  unavailable: ['badge-neutral', 'not in this deployment', <AlertTriangle size={12} />],
  fail: ['badge-danger', 'failing', <XCircle size={12} />],
  missing: ['badge-danger', 'missing', <XCircle size={12} />],
};

// Every MLOps stage on one page, in pipeline order; each card is read from the repo files that implement it.
export const LifecycleView: React.FC<LifecycleViewProps> = ({ data, loading, onSelectTab }) => {
  if (loading && !data) return <div className="card">Loading the MLOps lifecycle…</div>;
  if (!data) return <div className="card">The lifecycle is not available.</div>;
  return (
    <div>
      <div className="section-header">
        <div>
          <h1 className="section-title">MLOps lifecycle</h1>
          <p className="section-desc">
            From data to governance: what is in place for each stage, read from the repository at request time.
          </p>
        </div>
      </div>
      <ol className="lc-flow" aria-label="Pipeline stages in order">
        {data.stages.map((s, i) => (
          <li key={s.id}>
            <a href={`#lc-${s.id}`}><span className="lc-n">{i + 1}</span>{s.name}</a>
          </li>
        ))}
      </ol>
      <div className="lc-grid">
        {data.stages.map((s, i) => {
          const [cls, label, icon] = BADGE[s.status] || BADGE.unavailable;
          return (
            <section className="card lc-card" id={`lc-${s.id}`} key={s.id}>
              <div className="card-title">
                <span>{i + 1}. {s.name}</span>
                <span className={`badge ${cls}`}>{icon} {label}</span>
              </div>
              <ul className="lc-facts">
                {s.facts.map((f, j) => <li key={j}>{f}</li>)}
              </ul>
              <div className="lc-files">
                {s.files.map((f) => <code key={f}>{f}</code>)}
              </div>
              {s.tab !== 'lifecycle' && (
                <button className="btn btn-secondary lc-more" onClick={() => onSelectTab(s.tab)}>
                  <span>Details</span><ArrowRight size={14} />
                </button>
              )}
            </section>
          );
        })}
      </div>
    </div>
  );
};
