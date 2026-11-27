import React from 'react';

interface SummaryCardProps {
  title: string;
  value: string | number;
  subtext?: string;
  badge?: {
    text: string;
    type: 'success' | 'warning' | 'danger' | 'primary' | 'neutral';
  };
  icon?: React.ReactNode;
}

export const SummaryCard: React.FC<SummaryCardProps> = ({
  title,
  value,
  subtext,
  badge,
  icon,
}) => {
  return (
    <div className="card">
      <div className="card-title">
        <span>{title}</span>
        {icon && <span style={{ color: 'var(--ink-subtle)' }}>{icon}</span>}
      </div>
      <div className="card-value">{value}</div>
      <div className="card-subtext">
        {badge && (
          <span className={`badge badge-${badge.type}`}>{badge.text}</span>
        )}
        {subtext && <span>{subtext}</span>}
      </div>
    </div>
  );
};
