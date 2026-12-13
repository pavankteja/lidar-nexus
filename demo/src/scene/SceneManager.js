import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { CSS2DRenderer, CSS2DObject } from 'three/addons/renderers/CSS2DRenderer.js';

const MAX_POINTS = 200_000;
const MAX_TRAJ_STEPS = 15;
const TRAIL_TTC_S = 6.0;
const TRAIL_NEAR_M = 15.0;

const _dummy = new THREE.Object3D();
const _trailColor = new THREE.Color();

export const CLASS_COLORS = {
  car: 0x4fc3f7,
  pedestrian: 0xffb74d,
  cyclist: 0x81c784,
  unknown: 0xb0bec5,
};

export const RISK_COLORS = {
  critical: 0xff3b4e,
  warning: 0xffc24d,
};

const POINT_VERTEX_SHADER =  `
  attribute float intensity;
  varying float vH;
  uniform float uMinZ;
  uniform float uMaxZ;
  uniform float uSize;
  void main() {
    vH = clamp((position.z - uMinZ) / (uMaxZ - uMinZ), 0.0, 1.0);
    vec4 mv = modelViewMatrix * vec4(position, 1.0);
    gl_PointSize = uSize * (60.0 / -mv.z);
    gl_Position = projectionMatrix * mv;
  }
`;

const POINT_FRAGMENT_SHADER =  `
  varying float vH;
  vec3 viridis(float t) {
    vec3 c0 = vec3(0.267, 0.005, 0.329);
    vec3 c1 = vec3(0.128, 0.567, 0.551);
    vec3 c2 = vec3(0.993, 0.906, 0.144);
    return t < 0.5 ? mix(c0, c1, t * 2.0) : mix(c1, c2, (t - 0.5) * 2.0);
  }
  void main() {
    vec2 uv = gl_PointCoord - 0.5;
    if (dot(uv, uv) > 0.25) discard;
    gl_FragColor = vec4(viridis(vH), 0.95);
  }
`;

class TrackVisual {
  constructor(scene, obj) {
    this.group = new THREE.Group();
    const color = CLASS_COLORS[obj.cls] ?? CLASS_COLORS.unknown;
    this.classColor = color;

    const boxGeom = new THREE.BoxGeometry(1, 1, 1);
    this.box = new THREE.LineSegments(
      new THREE.EdgesGeometry(boxGeom),
      new THREE.LineBasicMaterial({ color, transparent: true })
    );
    boxGeom.dispose();
    this.group.add(this.box);

    this.arrow = new THREE.ArrowHelper(
      new THREE.Vector3(1, 0, 0), new THREE.Vector3(0, 0, 0), 1, color, 0.5, 0.3
    );
    this.group.add(this.arrow);

    this.trailGeom = new THREE.BufferGeometry();
    this.trailGeom.setAttribute('position', new THREE.BufferAttribute(new Float32Array(30 * 3), 3));
    this.trailGeom.setAttribute('color', new THREE.BufferAttribute(new Float32Array(30 * 4), 4));
    this.trail = new THREE.Line(
      this.trailGeom,
      new THREE.LineBasicMaterial({ vertexColors: true, transparent: true })
    );
    this.trail.frustumCulled = false;
    this.group.add(this.trail);

    this.trailMesh = new THREE.InstancedMesh(
      new THREE.SphereGeometry(1, 8, 6),
      new THREE.MeshBasicMaterial({
        transparent: true, opacity: 0.9, depthWrite: false,
        blending: THREE.AdditiveBlending,
      }),
      MAX_TRAJ_STEPS
    );
    this.trailMesh.instanceColor = new THREE.InstancedBufferAttribute(
      new Float32Array(MAX_TRAJ_STEPS * 3), 3);
    this.trailMesh.count = 0;
    this.trailMesh.frustumCulled = false;
    this.group.add(this.trailMesh);

    const ghostGeom = new THREE.BoxGeometry(1, 1, 1);
    this.ghost = new THREE.LineSegments(
      new THREE.EdgesGeometry(ghostGeom),
      new THREE.LineBasicMaterial({ color, transparent: true, opacity: 0.28 })
    );
    ghostGeom.dispose();
    this.ghost.visible = false;
    this.group.add(this.ghost);

    const div = document.createElement('div');
    div.className = 'track-label';
    this.labelDiv = div;
    this.label = new CSS2DObject(div);
    this.group.add(this.label);

    this.color = new THREE.Color(color);
    scene.add(this.group);
  }

  update(obj, showLabel, showPred) {
    const [x, y, z] = obj.pos;
    const [l, w, h] = obj.dim;

    this.box.scale.set(l, w, h);
    this.box.rotation.z = obj.yaw;
    this.box.material.opacity = 0.35 + 0.65 * obj.conf;

    const riskColor = RISK_COLORS[obj.risk];
    this.color.setHex(riskColor ?? this.classColor);
    this.box.material.color.copy(this.color);
    if (obj.risk === 'critical') this.box.material.opacity = 1.0;

    const speed = Math.hypot(obj.vel[0], obj.vel[1]);
    this.arrow.visible = speed > 0.4;
    if (this.arrow.visible) {
      this.arrow.setDirection(new THREE.Vector3(obj.vel[0] / speed, obj.vel[1] / speed, 0));
      this.arrow.setLength(Math.min(1 + speed * 0.45, 8), 0.6, 0.35);
    }

    this.box.position.set(x, y, z);
    if (this.arrow.visible) this.arrow.position.set(x, y, z);
    this.label.position.set(x, y, z + h / 2 + 0.6);

    const trail = obj.trail ?? [];
    const pos = this.trailGeom.attributes.position;
    const col = this.trailGeom.attributes.color;
    for (let i = 0; i < trail.length; i++) {
      pos.setXYZ(i, trail[i][0], trail[i][1], trail[i][2]);
      const age = trail.length > 1 ? i / (trail.length - 1) : 1;
      col.setXYZW(i, this.color.r, this.color.g, this.color.b, 0.05 + 0.4 * age);
    }
    pos.needsUpdate = true;
    col.needsUpdate = true;
    this.trailGeom.setDrawRange(0, trail.length);

    this._updateTrail(obj, showPred);

    this.label.visible = showLabel;
    const ttcTag = (obj.risk === 'critical' || obj.risk === 'warning')
      ? ` ⚠${obj.ttc.toFixed(1)}s` : '';
    this.labelDiv.textContent = `#${obj.id} ${obj.cls} ${(obj.conf * 100).toFixed(0)}%${ttcTag}`;
    this.labelDiv.style.borderColor = `#${this.color.getHexString()}`;
  }

  _updateTrail(obj, showPred) {
    const traj = showPred ? obj.trajectory : null;
    const positions = traj?.positions ?? [];
    const sigmas = traj?.sigmas ?? [];
    const distEgo = Math.hypot(obj.pos[0], obj.pos[1]);
    const relevant = (obj.ttc != null && obj.ttc < TRAIL_TTC_S) || distEgo < TRAIL_NEAR_M;
    const n = relevant ? Math.min(positions.length, MAX_TRAJ_STEPS) : 0;
    this.trailMesh.count = n;
    if (n < 2) {
      this.trailMesh.visible = false;
      this.ghost.visible = false;
      return;
    }
    this.trailMesh.visible = true;
    for (let i = 0; i < n; i++) {
      const [px, py, pz] = positions[i];
      const sigma = sigmas[i] ?? 0;
      const r = Math.min(Math.max(sigma * 0.1, 0.1), 0.4);
      _dummy.position.set(px, py, pz);
      _dummy.scale.setScalar(r);
      _dummy.updateMatrix();
      this.trailMesh.setMatrixAt(i, _dummy.matrix);
      const fade = 0.6 + (0.05 - 0.6) * (i / (n - 1));
      _trailColor.setHex(this.classColor).multiplyScalar(fade * 1.6);
      this.trailMesh.setColorAt(i, _trailColor);
    }
    this.trailMesh.instanceMatrix.needsUpdate = true;
    this.trailMesh.instanceColor.needsUpdate = true;

    const last = positions[n - 1];
    this.ghost.visible = true;
    this.ghost.position.set(last[0], last[1], last[2]);
    this.ghost.scale.set(obj.dim[0], obj.dim[1], obj.dim[2]);
    this.ghost.rotation.z = obj.yaw;
    this.ghost.material.color.copy(this.color);
  }

  dispose(scene) {
    this.labelDiv.remove();
    scene.remove(this.group);
    this.box.geometry.dispose();
    this.box.material.dispose();
    this.trailGeom.dispose();
    this.trail.material.dispose();
    this.trailMesh.geometry.dispose();
    this.trailMesh.material.dispose();
    this.ghost.geometry.dispose();
    this.ghost.material.dispose();
  }
}

export class SceneManager {
  constructor(container) {
    this.container = container;
    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(0x0a0a0f);
    this.scene.up = new THREE.Vector3(0, 0, 1);

    const { clientWidth: w, clientHeight: h } = container;
    this.camera = new THREE.PerspectiveCamera(60, w / h, 0.1, 500);
    this.camera.up.set(0, 0, 1);
    this.camera.position.set(-32, 0, 24);

    this.renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: 'high-performance' });
    this.renderer.setSize(w, h);
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    container.appendChild(this.renderer.domElement);

    this.labelRenderer = new CSS2DRenderer();
    this.labelRenderer.setSize(w, h);
    this.labelRenderer.domElement.className = 'label-layer';
    container.appendChild(this.labelRenderer.domElement);

    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.08;
    this.controls.target.set(10, 0, 0);

    this.scene.add(new THREE.AmbientLight(0xffffff, 0.7));
    const dir = new THREE.DirectionalLight(0xffffff, 0.8);
    dir.position.set(-20, 10, 30);
    this.scene.add(dir);

    this.groundGroup = new THREE.Group();
    this.scene.add(this.groundGroup);
    this._groundZ = 0;

    this._buildRangeRings();
    this._buildEgo();

    this.pointGeom = new THREE.BufferGeometry();
    this.positionAttr = new THREE.BufferAttribute(new Float32Array(MAX_POINTS * 3), 3);
    this.positionAttr.setUsage(THREE.DynamicDrawUsage);
    this.pointGeom.setAttribute('position', this.positionAttr);
    this.pointGeom.setDrawRange(0, 0);
    this.pointMaterial = new THREE.ShaderMaterial({
      vertexShader: POINT_VERTEX_SHADER,
      fragmentShader: POINT_FRAGMENT_SHADER,
      uniforms: { uMinZ: { value: -1 }, uMaxZ: { value: 6 }, uSize: { value: 1.6 } },
      transparent: true,
      depthWrite: false,
    });
    this.points = new THREE.Points(this.pointGeom, this.pointMaterial);
    this.points.frustumCulled = false;
    this.scene.add(this.points);

    this.tracks = new Map();
    this.gtGroup = new THREE.Group();
    this.gtGroup.visible = false;
    this.scene.add(this.gtGroup);
    this.gtPool = [];

    this.options = { showLabels: true, showGt: false, showPred: true, lod: 0, classVisible: { car: true, pedestrian: true, cyclist: true } };

    this._fpsFrames = 0;
    this._fpsT0 = performance.now();
    this.renderFps = 0;

    this._onResize = () => this.resize();
    window.addEventListener('resize', this._onResize);
    this._animate();
  }

  _buildRangeRings() {
    const ringMat = new THREE.LineBasicMaterial({ color: 0x2a3450, transparent: true, opacity: 0.35 });
    const fadedMat = new THREE.LineBasicMaterial({ color: 0x1c2438, transparent: true, opacity: 0.22 });
    for (let r = 10; r <= 70; r += 10) {
      const pts = [];
      for (let i = 0; i <= 96; i++) {
        const a = (i / 96) * Math.PI * 2;
        pts.push(new THREE.Vector3(Math.cos(a) * r, Math.sin(a) * r, 0.01));
      }
      const ring = new THREE.Line(
        new THREE.BufferGeometry().setFromPoints(pts),
        r % 20 === 0 ? ringMat : fadedMat
      );
      this.groundGroup.add(ring);

      if (r % 20 === 0) {
        const div = document.createElement('div');
        div.className = 'ring-label';
        div.textContent = `${r}m`;
        const label = new CSS2DObject(div);
        label.position.set(r, 0, 0.05);
        this.groundGroup.add(label);
      }
    }
    for (const a of [0, Math.PI / 2, Math.PI, -Math.PI / 2]) {
      const g = new THREE.BufferGeometry().setFromPoints([
        new THREE.Vector3(Math.cos(a) * 5, Math.sin(a) * 5, 0.01),
        new THREE.Vector3(Math.cos(a) * 70, Math.sin(a) * 70, 0.01),
      ]);
      this.groundGroup.add(new THREE.Line(g, fadedMat));
    }
  }

  _buildEgo() {
    const ego = new THREE.Group();
    const bodyMat = new THREE.MeshStandardMaterial({
      color: 0x10141f, metalness: 0.7, roughness: 0.35,
      emissive: 0x00e5ff, emissiveIntensity: 0.06,
    });
    const body = new THREE.Mesh(new THREE.BoxGeometry(4.4, 1.9, 0.9), bodyMat);
    body.position.z = 0.65;
    ego.add(body);
    const cabin = new THREE.Mesh(new THREE.BoxGeometry(2.2, 1.7, 0.65), bodyMat);
    cabin.position.set(-0.3, 0, 1.4);
    ego.add(cabin);

    const outline = new THREE.LineSegments(
      new THREE.EdgesGeometry(new THREE.BoxGeometry(4.4, 1.9, 0.9)),
      new THREE.LineBasicMaterial({ color: 0x00e5ff, transparent: true, opacity: 0.75 })
    );
    outline.position.z = 0.65;
    ego.add(outline);
    const cabinOutline = new THREE.LineSegments(
      new THREE.EdgesGeometry(new THREE.BoxGeometry(2.2, 1.7, 0.65)),
      new THREE.LineBasicMaterial({ color: 0x00e5ff, transparent: true, opacity: 0.45 })
    );
    cabinOutline.position.set(-0.3, 0, 1.4);
    ego.add(cabinOutline);

    const mast = new THREE.Mesh(
      new THREE.CylinderGeometry(0.09, 0.12, 0.5, 12),
      new THREE.MeshBasicMaterial({ color: 0x00e5ff })
    );
    mast.rotation.x = Math.PI / 2;
    mast.position.set(-0.3, 0, 1.95);
    ego.add(mast);
    this.egoRing = new THREE.Mesh(
      new THREE.RingGeometry(2.6, 2.85, 48),
      new THREE.MeshBasicMaterial({ color: 0x00e5ff, transparent: true, opacity: 0.3, side: THREE.DoubleSide, depthWrite: false })
    );
    this.egoRing.position.z = 0.03;
    ego.add(this.egoRing);

    this.groundGroup.add(ego);
  }

  _animate = () => {
    this._raf = requestAnimationFrame(this._animate);
    if (this.egoRing) {
      const t = performance.now() * 0.001;
      const s = 1 + 0.18 * ((t % 1.6) / 1.6);
      this.egoRing.scale.set(s, s, 1);
      this.egoRing.material.opacity = 0.34 * (1 - (t % 1.6) / 1.6);
    }
    this.controls.update();
    this.renderer.render(this.scene, this.camera);
    this.labelRenderer.render(this.scene, this.camera);
    this._fpsFrames++;
    const now = performance.now();
    if (now - this._fpsT0 > 500) {
      this.renderFps = (this._fpsFrames * 1000) / (now - this._fpsT0);
      this._fpsFrames = 0;
      this._fpsT0 = now;
    }
  };

  applyFrame(frame) {
    const gz = frame.meta.ground_z ?? 0;
    this._groundZ += (gz - this._groundZ) * 0.2;
    this.groundGroup.position.z = this._groundZ;
    this.pointMaterial.uniforms.uMinZ.value = this._groundZ;
    this.pointMaterial.uniforms.uMaxZ.value = this._groundZ + 7;

    const stride = 1 << (this.options.lod ?? 0);
    const n = Math.min(frame.nPoints, MAX_POINTS * stride);
    const src = frame.points;
    const dst = this.positionAttr.array;
    let kept = 0;
    for (let i = 0; i < n; i += stride, kept++) {
      dst[kept * 3] = src[i * 4];
      dst[kept * 3 + 1] = src[i * 4 + 1];
      dst[kept * 3 + 2] = src[i * 4 + 2];
    }
    this.positionAttr.needsUpdate = true;
    this.pointGeom.setDrawRange(0, kept);
    this._lastFrame = frame;

    const seen = new Set();
    for (const obj of frame.meta.objects ?? []) {
      if (!this.options.classVisible[obj.cls]) continue;
      seen.add(obj.id);
      let tv = this.tracks.get(obj.id);
      if (!tv) {
        tv = new TrackVisual(this.scene, obj);
        this.tracks.set(obj.id, tv);
      }
      tv.update(obj, this.options.showLabels, this.options.showPred);
    }
    for (const [id, tv] of this.tracks) {
      if (!seen.has(id)) {
        tv.dispose(this.scene);
        this.tracks.delete(id);
      }
    }

    this._updateGt(frame.meta.gt_boxes ?? []);
  }

  _updateGt(gtBoxes) {
    if (!this.options.showGt) { this.gtGroup.visible = false; return; }
    this.gtGroup.visible = true;
    while (this.gtPool.length < gtBoxes.length) {
      const geom = new THREE.BoxGeometry(1, 1, 1);
      const edges = new THREE.LineSegments(
        new THREE.EdgesGeometry(geom),
        new THREE.LineDashedMaterial({ color: 0xffffff, dashSize: 0.4, gapSize: 0.25, transparent: true, opacity: 0.8 })
      );
      geom.dispose();
      this.gtGroup.add(edges);
      this.gtPool.push(edges);
    }
    this.gtPool.forEach((mesh, i) => {
      if (i < gtBoxes.length) {
        const g = gtBoxes[i];
        mesh.visible = true;
        mesh.position.set(...g.pos);
        mesh.scale.set(...g.dim);
        mesh.rotation.z = g.yaw;
        mesh.computeLineDistances();
      } else {
        mesh.visible = false;
      }
    });
  }

  setOptions(opts) {
    const prevLod = this.options.lod;
    Object.assign(this.options, opts);
    if (opts.classVisible) Object.assign(this.options.classVisible, opts.classVisible);
    if (opts.lod !== undefined && opts.lod !== prevLod && this._lastFrame) {
      this.applyFrame(this._lastFrame);
    }
  }

  setView(name) {
    const views = {
      front: [-38, 0, 6], top: [0.01, 0, 70], side: [10, -45, 12], orbit: [-32, 0, 24],
    };
    const [x, y, z] = views[name] ?? views.orbit;
    this.camera.position.set(x, y, z);
    this.controls.target.set(10, 0, 0);
  }

  resize() {
    const { clientWidth: w, clientHeight: h } = this.container;
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
    this.renderer.setSize(w, h);
    this.labelRenderer.setSize(w, h);
  }

  dispose() {
    cancelAnimationFrame(this._raf);
    window.removeEventListener('resize', this._onResize);
    for (const tv of this.tracks.values()) tv.dispose(this.scene);
    this.tracks.clear();
    this.renderer.dispose();
    this.container.replaceChildren();
  }
}
