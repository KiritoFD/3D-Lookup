import React, { useMemo } from 'react';
import { runActiveViewNomination, type SteleField } from '../engine/steleField';
import type { AgentEngineVersion } from '../engine/types';
import { SensorPreview2D } from './SensorPreview2D';

interface ActiveViewPanelProps {
  field: SteleField;
  engineVersion: AgentEngineVersion;
  onChangeEngineVersion: (v: AgentEngineVersion) => void;
  sensorYawDeg: number;
  sensorPitchDeg: number;
  azimuthDeg: number;
  elevationDeg: number;
  onSelectPose: (yawDeg: number, pitchDeg: number) => void;
}

// Curved weathered zone & chipped flank ROI where local surface normal tilts away from global front
const CURVED_WEATHERED_ROI: [number, number, number, number] = [505, 305, 705, 695];

export const ActiveViewPanel: React.FC<ActiveViewPanelProps> = ({
  field,
  engineVersion,
  onChangeEngineVersion,
  sensorYawDeg,
  sensorPitchDeg,
  azimuthDeg,
  elevationDeg,
  onSelectPose,
}) => {
  const result = useMemo(
    () => runActiveViewNomination(field, CURVED_WEATHERED_ROI, engineVersion),
    [field, engineVersion],
  );

  const baselineResult = useMemo(
    () => runActiveViewNomination(field, CURVED_WEATHERED_ROI, 'baseline'),
    [field],
  );

  return (
    <div className="flex flex-col gap-5 p-4">
      <div>
        <h2 className="text-sm font-semibold text-[#f1f5f9]">曲面法向校准与主动视角 (nominate)</h2>
        <p className="mt-1 text-xs leading-relaxed text-[#94a3b8]">
          针对曲碑侧弧、风化浅槽与崩裂陡壁，优化版通过 64px→112px 两阶段粗到细评估局部法向对齐度 cos(θ) 与刻壁采光增益，减少掠射畸变并节省内部预览像素算力。
        </p>
      </div>

      {/* Strategy Switcher */}
      <div className="grid grid-cols-2 gap-1 border border-white/8 bg-[#0e1115] p-1">
        <button
          type="button"
          onClick={() => onChangeEngineVersion('optimized')}
          className={`px-3 py-1.5 text-xs font-medium transition-colors whitespace-nowrap ${
            engineVersion === 'optimized'
              ? 'bg-[#222833] text-[#f8fafc]'
              : 'text-[#8b96a6] hover:text-[#e6eaf0]'
          }`}
        >
          优化版 · 粗到细两阶段
        </button>
        <button
          type="button"
          onClick={() => onChangeEngineVersion('baseline')}
          className={`px-3 py-1.5 text-xs font-medium transition-colors whitespace-nowrap ${
            engineVersion === 'baseline'
              ? 'bg-[#222833] text-[#f8fafc]'
              : 'text-[#8b96a6] hover:text-[#e6eaf0]'
          }`}
        >
          基线版 · 全量 112px
        </button>
      </div>

      {/* Key metrics row */}
      <div className="grid grid-cols-3 gap-3 border-y border-white/8 py-3">
        <div>
          <div className="text-[11px] text-[#8b96a6]">最优推荐角</div>
          <div className="font-mono-tabular mt-0.5 text-sm font-semibold text-[#3fb97f]">
            {result.bestYawDeg >= 0 ? `+${result.bestYawDeg}°` : `${result.bestYawDeg}°`} /{' '}
            {result.bestPitchDeg}°
          </div>
        </div>
        <div>
          <div className="text-[11px] text-[#8b96a6]">预览处理像素</div>
          <div className="font-mono-tabular mt-0.5 text-sm font-semibold text-[#f1f5f9]">
            {result.previewPixelsProcessed.toLocaleString()}
          </div>
        </div>
        <div>
          <div className="text-[11px] text-[#8b96a6]">较基线节省</div>
          <div className="font-mono-tabular mt-0.5 text-sm font-semibold text-[#d99b43]">
            {engineVersion === 'optimized'
              ? `−${result.computeSavingPct}%`
              : `0% (${baselineResult.totalInternalRasters} 次)`}
          </div>
        </div>
      </div>

      {/* Side-by-side live resampled sensor comparison: Flat Neutral vs Detrended Local Relief */}
      <div className="grid grid-cols-2 gap-3">
        <SensorPreview2D
          field={field}
          mode="neutral"
          yawDeg={0}
          pitchDeg={0}
          azimuthDeg={azimuthDeg}
          elevationDeg={elevationDeg}
          rect1000={CURVED_WEATHERED_ROI}
          title="常规正面中性光"
          subtitle="浅刻痕难以分辨"
        />
        <SensorPreview2D
          field={field}
          mode="relief_local"
          yawDeg={sensorYawDeg}
          pitchDeg={sensorPitchDeg}
          azimuthDeg={azimuthDeg}
          elevationDeg={elevationDeg}
          rect1000={CURVED_WEATHERED_ROI}
          localContrastBoost
          title={`局部去趋势重采样`}
          subtitle={`(${sensorYawDeg >= 0 ? `+${sensorYawDeg}` : sensorYawDeg}°, ${sensorPitchDeg}°)`}
        />
      </div>

      {/* Candidate Ranking Table */}
      <div className="flex flex-col gap-1.5">
        <div className="flex items-baseline justify-between text-xs">
          <span className="font-semibold text-[#e6eaf0]">候选视角法向与掠射评分表</span>
          <span className="font-mono-tabular text-[11px] text-[#8b96a6]">
            {result.strategy === 'coarse_to_fine_2stage' ? '64px 粗筛 → 112px 精算' : '7 × 112px 均匀评估'}
          </span>
        </div>

        <div className="overflow-hidden border border-white/8">
          <table className="w-full text-left text-xs">
            <thead>
              <tr className="border-b border-white/8 bg-[#181d25] text-[11px] text-[#8b96a6]">
                <th className="px-2.5 py-2 font-medium">视角 (Yaw/Pitch)</th>
                <th className="px-2 py-2 text-right font-medium">法向对齐</th>
                <th className="px-2 py-2 text-right font-medium">刻壁增益</th>
                <th className="px-2.5 py-2 text-right font-medium">总分</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-white/6">
              {result.candidates.map((c, idx) => {
                const isSelected = c.yawDeg === sensorYawDeg && c.pitchDeg === sensorPitchDeg;
                return (
                  <tr
                    key={`${c.yawDeg}_${c.pitchDeg}`}
                    onClick={() => onSelectPose(c.yawDeg, c.pitchDeg)}
                    className={`cursor-pointer transition-colors ${
                      isSelected
                        ? 'bg-[#d99b43]/14 text-[#f8fafc]'
                        : 'text-[#cbd5e1] hover:bg-white/[0.03]'
                    }`}
                  >
                    <td className="px-2.5 py-2 font-mono-tabular">
                      <span className="mr-1.5 text-[#8b96a6]">{idx + 1}.</span>
                      <span>
                        {c.yawDeg >= 0 ? `+${c.yawDeg}°` : `${c.yawDeg}°`} / {c.pitchDeg}°
                      </span>
                      <span className="ml-1.5 text-[10px] text-[#7b8796]">
                        {c.stage === 'refined_112'
                          ? '精算'
                          : c.stage === 'coarse_only'
                            ? '粗筛'
                            : '112'}
                      </span>
                    </td>
                    <td className="px-2 py-2 text-right font-mono-tabular">
                      {c.normalAlignmentCos.toFixed(3)}
                    </td>
                    <td className="px-2 py-2 text-right font-mono-tabular text-[#94a3b8]">
                      +{(c.grazingGainFraction * 100).toFixed(1)}%
                    </td>
                    <td
                      className={`px-2.5 py-2 text-right font-mono-tabular font-semibold ${
                        idx === 0 ? 'text-[#3fb97f]' : 'text-[#cbd5e1]'
                      }`}
                    >
                      {c.score.toFixed(4)}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
        <p className="text-[11px] leading-relaxed text-[#7b8796]">
          注：仅作几何采样规划，不替模型识字。对于完全磨平的石面，高密去趋势重采样会给出零凹深反证并保持弃答 null。
        </p>
      </div>
    </div>
  );
};
