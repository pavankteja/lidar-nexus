const MAGIC_F32 = 0x4e455855;
const MAGIC_Q16 = 0x4e455851;
const Q_SCALE = 1 / 200;
export const HEADER_SIZE = 32;

export async function inflate(buffer) {
  const u8 = new Uint8Array(buffer);
  if (u8.length < 2 || u8[0] !== 0x1f || u8[1] !== 0x8b) return buffer;
  const stream = new Blob([buffer]).stream().pipeThrough(new DecompressionStream('gzip'));
  return new Response(stream).arrayBuffer();
}

export function parseFrame(buffer) {
  const dv = new DataView(buffer);
  const magic = dv.getUint32(0, true);
  if (magic !== MAGIC_F32 && magic !== MAGIC_Q16) {
    throw new Error(`bad magic 0x${magic.toString(16)}`);
  }
  const seq = dv.getUint32(4, true);
  const timestampMs = dv.getFloat64(8, true);
  const nPoints = dv.getUint32(16, true);
  const nObjects = dv.getUint32(20, true);
  const metaLen = dv.getUint32(24, true);
  const lodLevel = dv.getUint32(28, true) & 0xff;

  let points, pointsEnd;
  if (magic === MAGIC_F32) {
    pointsEnd = HEADER_SIZE + nPoints * 16;
    points = new Float32Array(buffer, HEADER_SIZE, nPoints * 4);
  } else {
    const xyz = new Int16Array(buffer, HEADER_SIZE, nPoints * 3);
    const intensity = new Uint8Array(buffer, HEADER_SIZE + nPoints * 6, nPoints);
    pointsEnd = HEADER_SIZE + nPoints * 7;
    points = new Float32Array(nPoints * 4);
    for (let i = 0; i < nPoints; i++) {
      points[i * 4] = xyz[i * 3] * Q_SCALE;
      points[i * 4 + 1] = xyz[i * 3 + 1] * Q_SCALE;
      points[i * 4 + 2] = xyz[i * 3 + 2] * Q_SCALE;
      points[i * 4 + 3] = intensity[i] / 255;
    }
  }
  const metaBytes = new Uint8Array(buffer, pointsEnd, metaLen);
  const meta = JSON.parse(new TextDecoder().decode(metaBytes));

  return { seq, timestampMs, nPoints, nObjects, points, meta, lodLevel };
}
