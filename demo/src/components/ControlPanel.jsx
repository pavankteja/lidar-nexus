const LOD_NAMES = ['Full', 'Balanced', 'Light', 'Minimal'];

export function ModeButton({ paused, onToggle }) {
  return (
    <button className={paused ? 'mode-btn paused' : 'mode-btn'} onClick={onToggle}>
      {paused ? (
        <>
          <svg className="mode-icon" viewBox="0 0 16 16"><path d="M2 3l6 5-6 5zM8 3l6 5-6 5z" /></svg>
          GO LIVE
        </>
      ) : (
        <>LIVE</>
      )}
    </button>
  );
}

export function Section({ title, children }) {
  return (
    <section className="ctl-section">
      <div className="lbl">{title}</div>
      {children}
    </section>
  );
}

export default function ControlPanel({
  lod, onLod, classVisible, onClassToggle, showGt, onGtToggle,
  showLabels, onLabelsToggle, showPred, onPredToggle,
  onView, paused, onTogglePause,
}) {
  const toggles = [
    ['Track labels', showLabels, onLabelsToggle],
    ['Trajectories', showPred, onPredToggle],
    ['Ground truth', showGt, onGtToggle],
  ];
  return (
    <div className="panel glass">
      <div className="panel-head">
        <div className="brand">NEXUS</div>
        <ModeButton paused={paused} onToggle={onTogglePause} />
      </div>

      <Section title="Level of detail">
        <div className="seg">
          {LOD_NAMES.map((name, i) => (
            <button key={name} className={i === lod ? 'on' : ''} onClick={() => onLod(i)}>{name}</button>
          ))}
        </div>
      </Section>

      <Section title="Classes">
        <div className="chips">
          {['car', 'pedestrian', 'cyclist'].map((cls) => (
            <button key={cls} className={classVisible[cls] ? `chip on chip-${cls}` : 'chip'}
                    onClick={() => onClassToggle(cls)}>
              {cls}
            </button>
          ))}
        </div>
      </Section>

      <Section title="Overlays">
        {toggles.map(([label, on, fn]) => (
          <label key={label} className="toggle">
            <input type="checkbox" checked={on} onChange={fn} />
            {label}
          </label>
        ))}
      </Section>

      <Section title="Camera">
        <div className="chips">
          {['orbit', 'front', 'top', 'side'].map((v) => (
            <button key={v} className="chip" onClick={() => onView(v)}>{v}</button>
          ))}
        </div>
      </Section>
    </div>
  );
}
