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
  localContrastBoost?: boolean;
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
  localContrastBoost = false,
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
      localContrastBoost,
      useBackPanel,
    });
  }, [field, mode, yawDeg, pitchDeg, azimuthDeg, elevationDeg, rect, localContrastBoost, useBackPanel]);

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
        <span className="text-xs font-medium text-[#ece7de] truncate">{title}</span>
        <span className="font-mono-tabular text-[11px] text-[#8f877b] shrink-0">{subtitle}</span>
      </div>
      <div
        onClick={handleClick}
        className="relative aspect-[4/5] w-full cursor-crosshair overflow-hidden border border-[#ece7de]/12 bg-[#141311]"
      >
        <canvas ref={canvasRef} width={256} height={320} className="h-full w-full object-cover" />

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
              fill="rgba(200,146,74,0.12)"
              stroke="#c8924a"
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
                  ? 'rgba(201,98,86,0.2)'
                  : selectedDamage.kind === 'suspected_crack'
                    ? 'rgba(94,166,128,0.22)'
                    : 'rgba(107,154,192,0.22)'
              }
              stroke={
                selectedDamage.kind === 'missing_surface'
                  ? '#c96256'
                  : selectedDamage.kind === 'suspected_crack'
                    ? '#5ea680'
                    : '#6b9ac0'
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
              stroke="#8fb7d8"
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
    <div className="border-t border-[#ece7de]/10 pt-3">
      <div className="flex items-baseline justify-between gap-2 text-xs">
        <span className="font-medium text-[#ece7de]">一维正交截面深度</span>
        <span className="font-mono-tabular text-[11px] text-[#9b9387]">
          最大凹深 {maxRelief.toFixed(2)} {unitLabel} · 命中 {hitCount}/{points.length}
        </span>
      </div>
      <svg viewBox="0 0 300 102" className="mt-2 w-full border border-[#ece7de]/10 bg-[#141210]">
        <line x1="28" y1="16" x2="284" y2="16" stroke="rgba(236,231,222,0.06)" strokeWidth="1" />
        <line x1="28" y1="50" x2="284" y2="50" stroke="rgba(236,231,222,0.06)" strokeWidth="1" />
        <line x1="28" y1="84" x2="284" y2="84" stroke="rgba(236,231,222,0.12)" strokeWidth="1" />

        {basePath && (
          <path
            d={basePath}
            fill="none"
            stroke="#c8924a"
            strokeOpacity="0.65"
            strokeWidth="1.2"
            strokeDasharray="3 2"
          />
        )}

        {surfaceSegments.map((d, idx) => (
          <path key={idx} d={d} fill="none" stroke="#8fb7d8" strokeWidth="1.75" />
        ))}

        <text x="4" y="20" fill="#8f877b" fontSize="8" fontFamily="monospace">
          {maxZ.toFixed(1)}
        </text>
        <text x="4" y="86" fill="#8f877b" fontSize="8" fontFamily="monospace">
          {minZ.toFixed(1)}
        </text>
        <text x="28" y="97" fill="#8f877b" fontSize="8" fontFamily="monospace">
          0 {unitLabel}
        </text>
        <text x="242" y="97" fill="#8f877b" fontSize="8" fontFamily="monospace">
          {maxDist.toFixed(0)} {unitLabel}
        </text>
      </svg>
    </div>
  );
};
