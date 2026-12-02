import React, { useEffect, useRef } from 'react';
import { renderSensorCanvas, type SteleField } from '../engine/steleField';
import type { DamageFeature, GlyphSlot, ProfilePoint, RenderMode } from '../engine/types';

interface SensorPreview2DProps {
  field: SteleField;
  mode: RenderMode;
  yawDeg: number;
  pitchDeg: number;
  azimuthDeg: number;
  elevationDeg: number;
  rect1000?: [number, number, number, number];
  maskCoverToGrey?: boolean;
  useBackPanel?: boolean;
  selectedGlyph?: GlyphSlot | null;
  selectedDamage?: DamageFeature | null;
  profileLine?: [[number, number], [number, number]];
  onClickPoint?: (u1000: number, v1000: number) => void;
  title: string;
  subtitle: string;
}

export const SensorPreview2D: React.FC<SensorPreview2DProps> = ({
  field,
  mode,
  yawDeg,
  pitchDeg,
  azimuthDeg,
  elevationDeg,
  rect1000,
  maskCoverToGrey = false,
  useBackPanel = false,
  selectedGlyph,
  selectedDamage,
  profileLine,
  onClickPoint,
  title,
  subtitle,
}) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const rect = rect1000 ?? [0, 0, 1000, 1000];

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    renderSensorCanvas(canvas, field, {
      mode,
      yawDeg,
      pitchDeg,
      azimuthDeg,
      elevationDeg,
      rect1000: rect,
      maskCoverToGrey,
      useBackPanel,
    });
  }, [field, mode, yawDeg, pitchDeg, azimuthDeg, elevationDeg, rect, maskCoverToGrey, useBackPanel]);

  const toPctX = (u1000: number) => ((u1000 - rect[0]) / Math.max(1, rect[2] - rect[0])) * 100;
  const toPctY = (v1000: number) => ((v1000 - rect[1]) / Math.max(1, rect[3] - rect[1])) * 100;

  const handleClick = (e: React.MouseEvent<HTMLDivElement>) => {
    if (!onClickPoint) return;
    const box = e.currentTarget.getBoundingClientRect();
    const rx = (e.clientX - box.left) / box.width;
    const ry = (e.clientY - box.top) / box.height;
    const u = Math.round(rect[0] + rx * (rect[2] - rect[0]));
    const v = Math.round(rect[1] + ry * (rect[3] - rect[1]));
    onClickPoint(u, v);
  };

  return (
    <div className="flex flex-col gap-2">
      <div className="flex items-baseline justify-between gap-2">
        <span className="text-xs font-semibold text-[#e6eaf0]">{title}</span>
        <span className="font-mono-tabular text-[11px] text-[#8b96a6]">{subtitle}</span>
      </div>
      <div
        onClick={handleClick}
        className="relative aspect-[4/5] w-full cursor-crosshair overflow-hidden border border-white/10 bg-[#191c20]"
      >
        <canvas ref={canvasRef} width={256} height={320} className="h-full w-full object-cover" />

        {/* Vector overlays aligned in normalized [0..1000] camera space */}
        <svg
          viewBox="0 0 100 100"
          preserveAspectRatio="none"
          className="pointer-events-none absolute inset-0 h-full w-full"
        >
          {selectedGlyph && (
            <rect
              x={toPctX(selectedGlyph.bbox1000[0])}
              y={toPctY(selectedGlyph.bbox1000[1])}
              width={toPctX(selectedGlyph.bbox1000[2]) - toPctX(selectedGlyph.bbox1000[0])}
              height={toPctY(selectedGlyph.bbox1000[3]) - toPctY(selectedGlyph.bbox1000[1])}
              fill="rgba(217,155,67,0.12)"
              stroke="#d99b43"
              strokeWidth={0.9}
            />
          )}

          {selectedDamage && (
            <polygon
              points={selectedDamage.polygon1000
                .map(([u, v]) => `${toPctX(u)},${toPctY(v)}`)
                .join(' ')}
              fill={
                selectedDamage.kind === 'missing_surface'
                  ? 'rgba(230,44,150,0.18)'
                  : selectedDamage.kind === 'suspected_crack'
                    ? 'rgba(63,185,127,0.22)'
                    : 'rgba(90,167,232,0.22)'
              }
              stroke={
                selectedDamage.kind === 'missing_surface'
                  ? '#e62c96'
                  : selectedDamage.kind === 'suspected_crack'
                    ? '#3fb97f'
                    : '#5aa7e8'
              }
              strokeWidth={0.9}
            />
          )}

          {profileLine && (
            <line
              x1={toPctX(profileLine[0][0])}
              y1={toPctY(profileLine[0][1])}
              x2={toPctX(profileLine[1][0])}
              y2={toPctY(profileLine[1][1])}
              stroke="#60a5fa"
              strokeWidth={0.9}
              strokeDasharray="2 1.2"
            />
          )}
        </svg>
      </div>
    </div>
  );
};

interface ProfileChartProps {
  points: ProfilePoint[];
  unitLabel: string;
}

export const ProfileChart1D: React.FC<ProfileChartProps> = ({ points, unitLabel }) => {
  const valid = points.filter((p) => p.depthMm !== null);
  const depths = valid.map((p) => p.depthMm as number);
  const minZ = depths.length ? Math.min(...depths) - 0.8 : -4;
  const maxZ = depths.length ? Math.max(...depths) + 0.8 : 4;
  const spanZ = Math.max(1e-3, maxZ - minZ);
  const maxDist = points.length ? points[points.length - 1].distMm : 100;

  const mapX = (t: number) => 28 + t * 256;
  const mapY = (z: number) => 84 - ((z - minZ) / spanZ) * 68;

  const basePath = points
    .filter((p) => p.baseMm !== null)
    .map((p, i) => `${i === 0 ? 'M' : 'L'}${mapX(p.t).toFixed(1)},${mapY(p.baseMm as number).toFixed(1)}`)
    .join(' ');

  // Break polyline across no-hit voids cleanly
  const surfaceSegments: string[] = [];
  let cur: string[] = [];
  points.forEach((p) => {
    if (p.depthMm === null) {
      if (cur.length > 1) surfaceSegments.push(cur.join(' '));
      cur = [];
    } else {
      cur.push(`${cur.length === 0 ? 'M' : 'L'}${mapX(p.t).toFixed(1)},${mapY(p.depthMm).toFixed(1)}`);
    }
  });
  if (cur.length > 1) surfaceSegments.push(cur.join(' '));

  const maxRelief = Math.max(0, ...valid.map((p) => p.reliefMm ?? 0));
  const hitCount = valid.length;

  return (
    <div className="border-t border-white/8 pt-3">
      <div className="flex items-baseline justify-between gap-2 text-xs">
        <span className="font-semibold text-[#e6eaf0]">1D 正交截面深度 (profile)</span>
        <span className="font-mono-tabular text-[11px] text-[#8b96a6]">
          最大凹深 {maxRelief.toFixed(2)} {unitLabel} · 命中 {hitCount}/{points.length}
        </span>
      </div>
      <svg viewBox="0 0 300 102" className="mt-2 w-full border border-white/8 bg-[#12161c]">
        {/* Reference grid lines */}
        <line x1="28" y1="16" x2="284" y2="16" stroke="rgba(255,255,255,0.06)" strokeWidth="1" />
        <line x1="28" y1="50" x2="284" y2="50" stroke="rgba(255,255,255,0.06)" strokeWidth="1" />
        <line x1="28" y1="84" x2="284" y2="84" stroke="rgba(255,255,255,0.12)" strokeWidth="1" />

        {/* Fitted base surface trend */}
        {basePath && (
          <path
            d={basePath}
            fill="none"
            stroke="#d99b43"
            strokeOpacity="0.65"
            strokeWidth="1.2"
            strokeDasharray="3 2"
          />
        )}

        {/* Measured mesh surface segments */}
        {surfaceSegments.map((d, idx) => (
          <path key={idx} d={d} fill="none" stroke="#60a5fa" strokeWidth="1.75" />
        ))}

        {/* Axis labels */}
        <text x="4" y="20" fill="#7b8796" fontSize="8" fontFamily="monospace">
          {maxZ.toFixed(1)}
        </text>
        <text x="4" y="86" fill="#7b8796" fontSize="8" fontFamily="monospace">
          {minZ.toFixed(1)}
        </text>
        <text x="28" y="97" fill="#7b8796" fontSize="8" fontFamily="monospace">
          0 {unitLabel}
        </text>
        <text x="242" y="97" fill="#7b8796" fontSize="8" fontFamily="monospace">
          {maxDist.toFixed(0)} {unitLabel}
        </text>
      </svg>
    </div>
  );
};
