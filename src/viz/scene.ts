import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { CSS2DObject, CSS2DRenderer } from 'three/examples/jsm/renderers/CSS2DRenderer.js';
import { LineMaterial } from 'three/examples/jsm/lines/LineMaterial.js';
import { LineSegments2 } from 'three/examples/jsm/lines/LineSegments2.js';
import { LineSegmentsGeometry } from 'three/examples/jsm/lines/LineSegmentsGeometry.js';
import type { HNSW, Vec2 } from '../hnsw';
import { C } from './colors';
import type { Highlight } from './highlight';

/** Половина стороны квадрата слоя в мировых единицах. Данные живут в [-1, 1]². */
export const HALF = 5;
const NODE_R = 0.1;
const FLASH_MS = 1400;

export type View = 'iso' | 'side' | 'top';

interface LineOpts {
  opacity?: number;
  dashed?: boolean;
  colors?: number[];
}

interface Flash {
  obj: LineSegments2;
  born: number;
}

interface CamAnim {
  fromPos: THREE.Vector3;
  toPos: THREE.Vector3;
  fromTarget: THREE.Vector3;
  toTarget: THREE.Vector3;
  start: number;
}

export class Viz {
  readonly renderer: THREE.WebGLRenderer;
  readonly camera: THREE.PerspectiveCamera;
  readonly controls: OrbitControls;
  private labelRenderer: CSS2DRenderer;
  private scene = new THREE.Scene();
  private lineMats = new Set<LineMaterial>();
  private size = new THREE.Vector2(1, 1);

  gap = 2.4;
  /** Потерянные точки (не находятся поиском по своим координатам) — подсвечиваются на всех слоях. */
  lost = new Set<number>();
  showIds = false;
  dirtyGraph = true;
  dirtyEdges = true;
  dirtyHl = true;

  private planes: THREE.Mesh[] = [];
  private borders: THREE.LineLoop[] = [];
  private labels: CSS2DObject[] = [];
  private nodes: THREE.InstancedMesh | null = null;
  private inst: { id: number; layer: number }[] = [];
  private edgeObjs: (LineSegments2 | null)[] = [];
  /** Односторонние рёбра: градиент от владельца списка (яркий конец) к цели (тёмный). */
  private onewayObjs: (LineSegments2 | null)[] = [];
  /** Исходящие рёбра узла, который сейчас раскрывается, — ровно то, куда поиск может пойти. */
  private outObj: LineSegments2 | null = null;
  /** Различать двусторонние и односторонние рёбра. */
  showDirection = true;
  /** Во время поиска показывать узлы и рёбра только того слоя, на котором идёт поиск. */
  soloSearchLayer = true;
  /** Показывать вертикальные колонны, соединяющие копии одной точки на разных слоях. */
  showPillars = true;
  /** Номера точек: подпись и точка, над которой она висит. */
  private idLabels: { id: number; lab: CSS2DObject }[] = [];
  private pillars: LineSegments2 | null = null;
  private trailObj: LineSegments2 | null = null;
  private probeObj: LineSegments2 | null = null;
  private queryLine: LineSegments2 | null = null;
  private queryMarker: THREE.Mesh;
  private ghost: THREE.Mesh;
  private entryRing: THREE.Mesh;
  private rings: THREE.Mesh[] = [];
  private flashes: Flash[] = [];
  private camAnim: CamAnim | null = null;
  private pulseInstance = -1;

  private sphereGeo = new THREE.SphereGeometry(NODE_R, 18, 14);
  private sphereGeoLow = new THREE.SphereGeometry(NODE_R, 8, 6);
  /** Масштаб узлов и рёбер от плотности: на тысячах точек сферы уменьшаются, линии тоньше. */
  private nodeScale = 1;
  private edgeK = 1;
  private ringGeo = new THREE.TorusGeometry(NODE_R * 2.4, NODE_R * 0.28, 8, 40).rotateX(Math.PI / 2);
  private nodeMat = new THREE.MeshStandardMaterial({ roughness: 0.45, metalness: 0.05 });
  private ringOkMat = new THREE.MeshBasicMaterial({ color: C.truthOk });
  private ringMissMat = new THREE.MeshBasicMaterial({ color: C.truthMiss });
  private raycaster = new THREE.Raycaster();
  private tmpM = new THREE.Matrix4();
  private tmpQ = new THREE.Quaternion();
  private tmpS = new THREE.Vector3();
  private tmpP = new THREE.Vector3();
  private tmpC = new THREE.Color();

  constructor(
    private container: HTMLElement,
    public index: HNSW,
    private hl: Highlight,
  ) {
    this.renderer = new THREE.WebGLRenderer({ antialias: true });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    this.renderer.setClearColor(C.bg);
    container.appendChild(this.renderer.domElement);

    this.labelRenderer = new CSS2DRenderer();
    this.labelRenderer.domElement.className = 'label-layer';
    container.appendChild(this.labelRenderer.domElement);

    this.camera = new THREE.PerspectiveCamera(42, 1, 0.1, 200);
    this.camera.position.set(11, 10, 13);
    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.08;

    this.scene.add(new THREE.AmbientLight(0xffffff, 1.6));
    const dir = new THREE.DirectionalLight(0xffffff, 2.2);
    dir.position.set(5, 12, 8);
    this.scene.add(dir);

    this.queryMarker = new THREE.Mesh(
      new THREE.OctahedronGeometry(NODE_R * 1.9),
      new THREE.MeshStandardMaterial({ color: C.query, emissive: C.query, emissiveIntensity: 0.5 }),
    );
    this.queryMarker.visible = false;
    this.scene.add(this.queryMarker);

    this.ghost = new THREE.Mesh(
      new THREE.SphereGeometry(NODE_R * 1.3, 16, 12),
      new THREE.MeshBasicMaterial({ color: 0xffffff, transparent: true, opacity: 0.35, depthWrite: false }),
    );
    this.ghost.visible = false;
    this.scene.add(this.ghost);

    this.entryRing = new THREE.Mesh(this.ringGeo, new THREE.MeshBasicMaterial({ color: C.entry }));
    this.entryRing.visible = false;
    this.scene.add(this.entryRing);

    new ResizeObserver(() => this.resize()).observe(container);
    this.resize();
    this.setView('iso', false);
  }

  // ---------- координаты ----------

  pos(id: number, layer: number, lift = 0): THREE.Vector3 {
    const n = this.index.nodes[id];
    return new THREE.Vector3(n.x * HALF, layer * this.gap + lift, n.y * HALF);
  }

  private posArr(id: number, layer: number, lift = 0.012): number[] {
    const n = this.index.nodes[id];
    return [n.x * HALF, layer * this.gap + lift, n.y * HALF];
  }

  private layers(): number {
    return Math.max(1, this.index.layerCount());
  }

  // ---------- линии ----------

  private lineObj(positions: number[], color: number, width: number, opts: LineOpts = {}): LineSegments2 | null {
    if (positions.length === 0) return null;
    const geo = new LineSegmentsGeometry();
    geo.setPositions(positions);
    if (opts.colors) geo.setColors(opts.colors);
    const mat = new LineMaterial({
      color: opts.colors ? 0xffffff : color,
      linewidth: width,
      vertexColors: !!opts.colors,
      transparent: true,
      opacity: opts.opacity ?? 1,
      dashed: !!opts.dashed,
      dashSize: 0.12,
      gapSize: 0.1,
      depthWrite: false,
    });
    mat.resolution.copy(this.size);
    this.lineMats.add(mat);
    const obj = new LineSegments2(geo, mat);
    if (opts.dashed) obj.computeLineDistances();
    this.scene.add(obj);
    return obj;
  }

  private dropLine(obj: LineSegments2 | null): null {
    if (obj) {
      this.scene.remove(obj);
      obj.geometry.dispose();
      obj.material.dispose();
      this.lineMats.delete(obj.material);
    }
    return null;
  }

  // ---------- построение графа ----------

  private rebuildGraph(): void {
    const L = this.layers();
    const nodes = this.index.nodes;

    for (const p of this.planes) {
      this.scene.remove(p);
      p.geometry.dispose();
      (p.material as THREE.Material).dispose();
    }
    for (const b of this.borders) {
      this.scene.remove(b);
      b.geometry.dispose();
      (b.material as THREE.Material).dispose();
    }
    for (const lab of this.labels) {
      lab.element.remove();
      lab.removeFromParent();
    }
    for (const { lab } of this.idLabels) {
      lab.element.remove();
      lab.removeFromParent();
    }
    this.planes = [];
    this.borders = [];
    this.labels = [];
    this.idLabels = [];

    const counts = new Array(L).fill(0);
    for (const n of nodes) for (let l = 0; l <= n.level; l++) counts[l]++;

    const planeGeo = new THREE.PlaneGeometry(HALF * 2.15, HALF * 2.15).rotateX(-Math.PI / 2);
    const s = HALF * 1.075;
    const borderGeo = new THREE.BufferGeometry().setFromPoints([
      new THREE.Vector3(-s, 0, -s),
      new THREE.Vector3(s, 0, -s),
      new THREE.Vector3(s, 0, s),
      new THREE.Vector3(-s, 0, s),
    ]);
    for (let l = 0; l < L; l++) {
      const plane = new THREE.Mesh(
        planeGeo,
        new THREE.MeshBasicMaterial({
          color: C.plane,
          transparent: true,
          opacity: 0.12,
          side: THREE.DoubleSide,
          depthWrite: false,
        }),
      );
      plane.position.y = l * this.gap;
      plane.userData.layer = l;
      plane.renderOrder = -1;
      this.scene.add(plane);
      this.planes.push(plane);

      const border = new THREE.LineLoop(borderGeo, new THREE.LineBasicMaterial({ color: C.border }));
      border.position.y = l * this.gap;
      this.scene.add(border);
      this.borders.push(border);

      const el = document.createElement('div');
      el.className = 'layer-label';
      el.innerHTML = `Слой ${l}<span>${counts[l]} точ.</span>`;
      const lab = new CSS2DObject(el);
      lab.position.set(-s - 0.3, l * this.gap, s + 0.3);
      this.scene.add(lab);
      this.labels.push(lab);
    }

    // узлы: по одной сфере на каждую копию точки на каждом её слое
    if (this.nodes) {
      this.scene.remove(this.nodes);
      this.nodes.dispose();
    }
    this.inst = [];
    for (const n of nodes) {
      for (let l = 0; l <= n.level; l++) {
        this.inst.push({ id: n.id, layer: l });
      }
    }
    const n = nodes.length;
    this.nodeScale = Math.min(1, 3.5 / Math.sqrt(Math.max(1, n)));
    this.edgeK = n > 3000 ? 0.45 : n > 800 ? 0.7 : 1;
    const geo = this.inst.length > 3000 ? this.sphereGeoLow : this.sphereGeo;
    this.nodes = new THREE.InstancedMesh(geo, this.nodeMat, Math.max(1, this.inst.length));
    this.nodes.count = this.inst.length;
    this.nodes.frustumCulled = false;
    this.scene.add(this.nodes);

    // вертикальные «колонны», соединяющие копии одной точки
    this.pillars = this.dropLine(this.pillars);
    const pp: number[] = [];
    for (const n of nodes) {
      if (n.level > 0) pp.push(...this.posArr(n.id, 0, 0), ...this.posArr(n.id, n.level, 0));
    }
    this.pillars = this.lineObj(pp, C.pillar, 1.2 * this.edgeK, { dashed: true, opacity: 0.4 + 0.4 * this.edgeK });

    // номера точек — над верхней копией
    if (this.showIds && nodes.length <= 400) {
      for (const n of nodes) {
        const el = document.createElement('div');
        el.className = 'node-id';
        el.textContent = String(n.id);
        const lab = new CSS2DObject(el);
        lab.position.copy(this.pos(n.id, n.level, 0.26));
        this.scene.add(lab);
        this.idLabels.push({ id: n.id, lab });
      }
    }

    this.dirtyGraph = false;
    this.dirtyEdges = true;
    this.dirtyHl = true;
  }

  private rebuildEdges(): void {
    for (let i = 0; i < this.edgeObjs.length; i++) this.edgeObjs[i] = this.dropLine(this.edgeObjs[i]);
    for (let i = 0; i < this.onewayObjs.length; i++) this.onewayObjs[i] = this.dropLine(this.onewayObjs[i]);
    this.edgeObjs = [];
    this.onewayObjs = [];
    const L = this.layers();
    const src = new THREE.Color(C.oneway);
    const dst = new THREE.Color(C.onewayEnd);
    const nodes = this.index.nodes;
    for (let l = 0; l < L; l++) {
      const mutual: number[] = [];
      const oneway: number[] = [];
      const colors: number[] = [];
      for (const n of nodes) {
        if (n.level < l) continue;
        for (const m of n.neighbors[l]) {
          // ребро n→m есть в списке n; обратное — только если m тоже хранит n
          const back = nodes[m].neighbors[l].includes(n.id);
          if (back || !this.showDirection) {
            if (n.id < m || !back) mutual.push(...this.posArr(n.id, l), ...this.posArr(m, l));
          } else {
            oneway.push(...this.posArr(n.id, l), ...this.posArr(m, l));
            colors.push(src.r, src.g, src.b, dst.r, dst.g, dst.b);
          }
        }
      }
      this.edgeObjs.push(this.lineObj(mutual, C.edge, 1.4 * this.edgeK, { opacity: 0.6 }));
      this.onewayObjs.push(this.lineObj(oneway, 0xffffff, 1.6 * this.edgeK, { opacity: 0.8, colors }));
    }
    this.dirtyEdges = false;
    this.dirtyHl = true;
  }

  // ---------- подсветка ----------

  private nodeStyle(id: number, layer: number): [number, number] {
    const hl = this.hl;
    if (hl.insertingId === id) return [C.query, 1.7];
    const active = hl.layer === null || hl.layer === layer;
    if (!active) return this.lost.has(id) ? [C.lost, 1.3] : [hl.op ? C.nodeDim : C.node, 1];
    if (id === hl.current) return [C.current, 1.9];
    if (hl.chosen.has(id)) return [C.chosen, 1.7];
    if (hl.rejected.has(id)) return [C.rejected, 1.35];
    if (hl.final.includes(id)) return [C.result, 1.7];
    if (id === hl.probe) return [C.probe, 1.6];
    if (hl.results.has(id)) return [C.result, 1.4];
    if (hl.expanded.has(id)) return [C.expanded, 1.3];
    if (hl.visited.has(id)) return [C.visited, 1.15];
    if (this.lost.has(id)) return [C.lost, 1.5];
    return [C.node, 1];
  }

  private updateHighlight(): void {
    const hl = this.hl;
    const L = this.layers();
    /** Единственный показываемый слой (режим «только слой поиска») или null — показывать все. */
    const solo = this.soloSearchLayer && hl.op === 'search' && hl.layer !== null ? hl.layer : null;
    const shown = (l: number) => solo === null || l === solo;

    if (this.nodes) {
      this.pulseInstance = -1;
      for (let i = 0; i < this.inst.length; i++) {
        const { id, layer } = this.inst[i];
        const [color, scale] = this.nodeStyle(id, layer);
        this.setInstance(i, id, layer, shown(layer) ? scale : 0);
        this.nodes.setColorAt(i, this.tmpC.setHex(color));
        if (id === hl.current && layer === hl.layer) this.pulseInstance = i;
      }
      this.nodes.instanceMatrix.needsUpdate = true;
      if (this.nodes.instanceColor) this.nodes.instanceColor.needsUpdate = true;
    }

    // акцент на активный слой
    for (let l = 0; l < L; l++) {
      const active = hl.layer === null ? true : hl.layer === l;
      const focus = hl.layer !== null && active;
      const pm = this.planes[l]?.material as THREE.MeshBasicMaterial | undefined;
      if (pm) pm.opacity = focus ? 0.3 : 0.12;
      const bm = this.borders[l]?.material as THREE.LineBasicMaterial | undefined;
      if (bm) bm.color.setHex(focus ? C.borderActive : C.border);
      const e = this.edgeObjs[l];
      if (e) e.visible = shown(l);
      if (this.onewayObjs[l]) this.onewayObjs[l]!.visible = shown(l);
      if (e) {
        e.material.color.setHex(active ? C.edge : C.edgeDim);
        e.material.opacity = (active ? (focus ? 0.95 : 0.6) : 0.3) * (0.5 + 0.5 * this.edgeK);
        e.material.linewidth = (focus ? 2 : 1.4) * this.edgeK;
      }
      const o = this.onewayObjs[l];
      if (o) {
        o.material.opacity = (active ? (focus ? 1 : 0.75) : 0.3) * (0.5 + 0.5 * this.edgeK);
        o.material.linewidth = (focus ? 2.4 : 1.6) * this.edgeK;
      }
      this.labels[l]?.element.classList.toggle('active', focus);
    }
    if (this.pillars) this.pillars.visible = this.showPillars && solo === null;
    // номера точек: обычно над верхней копией, в режиме одного слоя — на нём
    for (const { id, lab } of this.idLabels) {
      const level = this.index.nodes[id].level;
      lab.visible = solo === null || level >= solo;
      lab.position.copy(this.pos(id, solo === null ? level : solo, 0.26));
    }

    // путь обхода
    this.trailObj = this.dropLine(this.trailObj);
    const tp: number[] = [];
    for (const s of hl.trail) tp.push(...this.posArr(s.a, s.la, 0.03), ...this.posArr(s.b, s.lb, 0.03));
    this.trailObj = this.lineObj(tp, C.trail, 4.5, { opacity: 0.95 });

    this.outObj = this.dropLine(this.outObj);
    if (hl.current !== null && hl.layer !== null) {
      const op: number[] = [];
      for (const m of this.index.nodes[hl.current].neighbors[hl.layer] ?? []) {
        op.push(...this.posArr(hl.current, hl.layer, 0.04), ...this.posArr(m, hl.layer, 0.04));
      }
      this.outObj = this.lineObj(op, C.out, 3.2, { opacity: 0.95 });
    }

    this.probeObj = this.dropLine(this.probeObj);
    if (hl.probe !== null && hl.current !== null && hl.layer !== null) {
      this.probeObj = this.lineObj(
        [...this.posArr(hl.current, hl.layer, 0.03), ...this.posArr(hl.probe, hl.layer, 0.03)],
        C.probe,
        3,
      );
    }

    // запрос / вставляемая точка: вертикальный луч через все слои + маркер на активном слое
    this.queryLine = this.dropLine(this.queryLine);
    if (hl.query) {
      const x = hl.query.x * HALF;
      const z = hl.query.y * HALF;
      this.queryLine = this.lineObj([x, -0.4, z, x, (L - 1) * this.gap + 0.6, z], C.query, 1.6, {
        dashed: true,
        opacity: 0.85,
      });
      const ly = hl.layer ?? 0;
      const covered = hl.insertingId !== null && this.index.nodes[hl.insertingId].level >= ly;
      this.queryMarker.visible = !covered;
      this.queryMarker.position.set(x, ly * this.gap + 0.05, z);
    } else {
      this.queryMarker.visible = false;
    }

    // точка входа
    const ep = this.index.entry;
    this.entryRing.visible = ep >= 0 && shown(this.index.nodes[ep].level);
    if (ep >= 0) this.entryRing.position.copy(this.pos(ep, this.index.nodes[ep].level, 0.01));

    // кольца истинных ближайших соседей (перебор): зелёное — найдено, красное — пропущено
    for (const r of this.rings) this.scene.remove(r);
    this.rings = [];
    const found = new Set(hl.final);
    for (const id of hl.truth) {
      const ring = new THREE.Mesh(this.ringGeo, found.has(id) ? this.ringOkMat : this.ringMissMat);
      ring.position.copy(this.pos(id, 0, 0.01));
      ring.scale.setScalar(1.25);
      this.scene.add(ring);
      this.rings.push(ring);
    }

    this.dirtyHl = false;
  }

  private setInstance(i: number, id: number, layer: number, scale: number): void {
    const n = this.index.nodes[id];
    this.tmpP.set(n.x * HALF, layer * this.gap + NODE_R * 0.6, n.y * HALF);
    // подсвеченные узлы уменьшаем слабее, чтобы их было видно и в плотном графе
    this.tmpS.setScalar(scale > 1 ? scale * Math.max(this.nodeScale, 0.6) : scale * this.nodeScale);
    this.tmpM.compose(this.tmpP, this.tmpQ, this.tmpS);
    this.nodes!.setMatrixAt(i, this.tmpM);
  }

  flash(a: number, b: number, layer: number, kind: 'connect' | 'prune'): void {
    const obj = this.lineObj(
      [...this.posArr(a, layer, 0.05), ...this.posArr(b, layer, 0.05)],
      kind === 'connect' ? C.connect : C.prune,
      6,
    );
    if (obj) this.flashes.push({ obj, born: performance.now() });
  }

  clearFlashes(): void {
    for (const f of this.flashes) this.dropLine(f.obj);
    this.flashes = [];
  }

  // ---------- ввод ----------

  /** Точка на плоскости слоя под курсором, в координатах данных [-1, 1]². */
  pick(clientX: number, clientY: number): { p: Vec2; layer: number } | null {
    const rect = this.renderer.domElement.getBoundingClientRect();
    const ndc = new THREE.Vector2(
      ((clientX - rect.left) / rect.width) * 2 - 1,
      -((clientY - rect.top) / rect.height) * 2 + 1,
    );
    this.raycaster.setFromCamera(ndc, this.camera);
    const hit = this.raycaster.intersectObjects(this.planes, false)[0];
    if (!hit) return null;
    const x = hit.point.x / HALF;
    const y = hit.point.z / HALF;
    if (Math.abs(x) > 1 || Math.abs(y) > 1) return null;
    return { p: { x, y }, layer: hit.object.userData.layer as number };
  }

  setGhost(hit: { p: Vec2; layer: number } | null): void {
    this.ghost.visible = !!hit;
    if (hit) this.ghost.position.set(hit.p.x * HALF, hit.layer * this.gap + NODE_R, hit.p.y * HALF);
  }

  // ---------- камера ----------

  setView(view: View, animate = true): void {
    const cy = ((this.layers() - 1) * this.gap) / 2;
    const target = new THREE.Vector3(0, cy, 0);
    const pos =
      view === 'iso'
        ? new THREE.Vector3(11, cy + 8, 13)
        : view === 'side'
          ? new THREE.Vector3(0, cy + 0.5, 21)
          : new THREE.Vector3(0, cy + 20, 0.01);
    if (!animate) {
      this.camera.position.copy(pos);
      this.controls.target.copy(target);
      this.controls.update();
      return;
    }
    this.camAnim = {
      fromPos: this.camera.position.clone(),
      toPos: pos,
      fromTarget: this.controls.target.clone(),
      toTarget: target,
      start: performance.now(),
    };
  }

  /** Сдвинуть камеру вместе с точкой, на которую она смотрит, по вертикали на layers слоёв. */
  panLayers(layers: number): void {
    const dy = layers * Math.max(this.gap, 0.8);
    const a = this.camAnim;
    const pos = (a ? a.toPos : this.camera.position).clone();
    const target = (a ? a.toTarget : this.controls.target).clone();
    pos.y += dy;
    target.y += dy;
    this.camAnim = {
      fromPos: this.camera.position.clone(),
      toPos: pos,
      fromTarget: this.controls.target.clone(),
      toTarget: target,
      start: performance.now(),
    };
  }

  private resize(): void {
    const w = this.container.clientWidth;
    const h = this.container.clientHeight;
    this.renderer.setSize(w, h);
    this.labelRenderer.setSize(w, h);
    this.camera.aspect = w / Math.max(1, h);
    this.camera.updateProjectionMatrix();
    this.size.set(w, h);
    for (const m of this.lineMats) m.resolution.set(w, h);
  }

  // ---------- кадр ----------

  tick(now: number): void {
    if (this.dirtyGraph) this.rebuildGraph();
    if (this.dirtyEdges) this.rebuildEdges();
    if (this.dirtyHl) this.updateHighlight();

    this.flashes = this.flashes.filter((f) => {
      const age = (now - f.born) / FLASH_MS;
      if (age >= 1) {
        this.dropLine(f.obj);
        return false;
      }
      f.obj.material.opacity = 1 - age * age;
      return true;
    });

    if (this.pulseInstance >= 0 && this.nodes) {
      const { id, layer } = this.inst[this.pulseInstance];
      this.setInstance(this.pulseInstance, id, layer, 1.9 + 0.35 * Math.sin(now / 110));
      this.nodes.instanceMatrix.needsUpdate = true;
    }
    this.entryRing.rotation.y = now / 900;
    this.queryMarker.rotation.y = now / 500;

    if (this.camAnim) {
      const a = this.camAnim;
      const t = Math.min(1, (now - a.start) / 700);
      const e = t < 0.5 ? 2 * t * t : 1 - (-2 * t + 2) ** 2 / 2;
      this.camera.position.lerpVectors(a.fromPos, a.toPos, e);
      this.controls.target.lerpVectors(a.fromTarget, a.toTarget, e);
      if (t >= 1) this.camAnim = null;
    }
    this.controls.update();
    this.renderer.render(this.scene, this.camera);
    this.labelRenderer.render(this.scene, this.camera);
  }
}
