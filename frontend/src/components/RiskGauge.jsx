export default function RiskGauge({ risk }) {
  const ttc = risk?.min_ttc;
  const threats = risk?.n_threats ?? 0;
  const state = ttc == null ? 'clear' : ttc < 1.5 ? 'critical' : ttc < 3.5 ? 'warning' : 'clear';
  const pct = ttc == null ? 0 : Math.max(0, Math.min(1, 1 - ttc / 10));

  return (
    <div className={`side-card glass risk-card risk-state-${state}`}>
      <div className="side-title">COLLISION RISK</div>
      <div className="risk-main">
        {ttc != null ? (
          <div className="risk-ttc">{ttc.toFixed(1)}<span className="risk-unit">s to contact</span></div>
        ) : (
          <div className="risk-quiet">No conflict ahead</div>
        )}
        <div className={`risk-badge badge-${state}`}>{state.toUpperCase()}</div>
      </div>
      <div className="risk-bar">
        <div className="risk-bar-fill" style={{ width: `${pct * 100}%` }} />
      </div>
      <div className="risk-sub">
        {threats ? `${threats} object${threats === 1 ? '' : 's'} closing in` : 'Nothing closing in'}
      </div>
    </div>
  );
}
