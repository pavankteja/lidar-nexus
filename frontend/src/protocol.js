const MAGIC = 0x4e455855;
export const HEADER_SIZE = 32;

export function parseFrame(buffer) {
  const dv = new DataView(buffer);
  const magic = dv.getUint32(0, true);
  if (magic !== MAGIC) throw new Error(`bad magic 0x${magic.toString(16)}`);
  const seq = dv.getUint32(4, true);
  const timestampMs = dv.getFloat64(8, true);
  const nPoints = dv.getUint32(16, true);
  const nObjects = dv.getUint32(20, true);
  const metaLen = dv.getUint32(24, true);
  const lodLevel = dv.getUint32(28, true) & 0xff;

  const pointsEnd = HEADER_SIZE + nPoints * 16;
  const points = new Float32Array(buffer, HEADER_SIZE, nPoints * 4);
  const metaBytes = new Uint8Array(buffer, pointsEnd, metaLen);
  const meta = JSON.parse(new TextDecoder().decode(metaBytes));

  return { seq, timestampMs, nPoints, nObjects, points, meta, lodLevel };
}
