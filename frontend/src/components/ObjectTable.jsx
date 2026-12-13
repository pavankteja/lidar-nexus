const RISK_ORDER = { critical: 0, warning: 1, low: 2, none: 3 };

export default function ObjectTable({ objects }) {
  const rows = [...(objects ?? [])].sort((a, b) => {
    const r = RISK_ORDER[a.risk] - RISK_ORDER[b.risk];
    if (r !== 0) return r;
    return Math.hypot(a.pos[0], a.pos[1]) - Math.hypot(b.pos[0], b.pos[1]);
  });

  return (
    <div className="side-card glass objects-card">
      <div className="side-title">TRACKED OBJECTS <span className="side-count">{rows.length}</span></div>
      <div className="obj-table-wrap">
        <table className="obj-table">
          <thead>
            <tr><th>ID</th><th>CLASS</th><th>DIST</th><th>SPEED</th><th>TTC</th></tr>
          </thead>
          <tbody>
            {rows.map((o) => {
              const dist = Math.hypot(o.pos[0], o.pos[1]);
              const speed = Math.hypot(o.vel[0], o.vel[1]) * 3.6;
              return (
                <tr key={o.id} className={`risk-${o.risk}`}>
                  <td className="mono">#{o.id}</td>
                  <td><span className={`dot dot-${o.cls}`} />{o.cls}</td>
                  <td className="mono">{dist.toFixed(1)}m</td>
                  <td className="mono">{speed.toFixed(0)}km/h</td>
                  <td className="mono">{o.ttc != null ? `${o.ttc.toFixed(1)}s` : ''}</td>
                </tr>
              );
            })}
            {rows.length === 0 && (
              <tr><td colSpan={5} className="obj-empty">no active tracks</td></tr>
            )}
          </tbody>
        </table>
      </div>
    </div>
  );
}
