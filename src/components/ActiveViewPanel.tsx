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
        <h2 className="text-sm font-semibold text-[#f0ebe2]">曲面法向校准与主动视角</h2>
        <p className="mt-1 text-xs leading-relaxed text-[#a59d90]">
          针对曲碑侧弧、风化浅槽与崩裂陡壁，两阶段策略先以 64px 粗筛再对高分候选用 112px 精算局部法向对齐度 cos(θ) 与刻壁采光增益，减少掠射畸变并降低预览像素开销。
        </p>
      </div>

      {/* Strategy Switcher */}
      <div className="grid grid-cols-2 gap-1 border border-[#ece7de]/10 bg-[#11100f] p-1">
        <button
          type="button"
          onClick={() => onChangeEngineVersion('optimized')}
          className={`px-3 py-1.5 text-xs font-medium transition-colors whitespace-nowrap ${
            engineVersion === 'optimized'
              ? 'bg-[#26231f] text-[#f0ebe2]'
              : 'text-[#9b9387] hover:text-[#ece7de]'
          }`}
        >
          两阶段粗到细
        </button>
        <button
          type="button"
          onClick={() => onChangeEngineVersion('baseline')}
          className={`px-3 py-1.5 text-xs font-medium transition-colors whitespace-nowrap ${
            engineVersion === 'baseline'
              ? 'bg-[#26231f] text-[#f0ebe2]'
              : 'text-[#9b9387] hover:text-[#ece7de]'
          }`}
        >
          基线全量 112px
        </button>
      </div>

      {/* Key metrics row */}
      <div className="grid grid-cols-3 gap-3 border-y border-[#ece7de]/10 py-3">
        <div>
          <div className="text-[11px] text-[#9b9387]">推荐采样角</div>
          <div className="font-mono-tabular mt-0.5 text-sm font-semibold text-[#7ec7a0]">
            {result.bestYawDeg >= 0 ? `+${result.bestYawDeg}°` : `${result.bestYawDeg}°`} /{' '}
            {result.bestPitchDeg}°
          </div>
        </div>
        <div>
          <div className="text-[11px] text-[#9b9387]">预览像素量</div>
          <div className="font-mono-tabular mt-0.5 text-sm font-semibold text-[#f0ebe2]">
            {result.previewPixelsProcessed.toLocaleString()}
          </div>
        </div>
        <div>
          <div className="text-[11px] text-[#9b9387]">算力变化</div>
          <div className="font-mono-tabular mt-0.5 text-sm font-semibold text-[#e9c080]">
            {engineVersion === 'optimized'
              ? `−${result.computeSavingPct}%`
              : `0% (${baselineResult.totalInternalRasters} 次)`}
          </div>
        </div>
      </div>

      {/* Side-by-side live resampled sensor comparison */}
      <div className="grid grid-cols-2 gap-3">
        <SensorPreview2D
          field={field}
          mode="neutral"
          yawDeg={0}
          pitchDeg={0}
          azimuthDeg={azimuthDeg}
          elevationDeg={elevationDeg}
          rect1000={CURVED_WEATHERED_ROI}
          title="正面石面原色"
          subtitle="0° 浅刻弱可见"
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
          title="局部去趋势浮雕"
          subtitle={`${sensorYawDeg >= 0 ? `+${sensorYawDeg}` : sensorYawDeg}° / ${sensorPitchDeg}°`}
        />
      </div>

      {/* Candidate Ranking Table */}
      <div className="flex flex-col gap-1.5">
        <div className="flex items-baseline justify-between text-xs">
          <span className="font-medium text-[#ece7de]">候选视角评分表</span>
          <span className="font-mono-tabular text-[11px] text-[#9b9387]">
            {result.strategy === 'coarse_to_fine_2stage' ? '64px 粗筛 → 112px 精算' : '7 × 112px 均匀评估'}
          </span>
        </div>

        <div className="overflow-hidden border border-[#ece7de]/10">
          <table className="w-full text-left text-xs">
            <thead>
              <tr className="border-b border-[#ece7de]/10 bg-[#1e1c19] text-[11px] text-[#9b9387]">
                <th className="px-2.5 py-2 font-medium">偏航 / 俯仰</th>
                <th className="px-2 py-2 text-right font-medium">法向对齐</th>
                <th className="px-2 py-2 text-right font-medium">刻壁增益</th>
                <th className="px-2.5 py-2 text-right font-medium">综合分</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[#ece7de]/6">
              {result.candidates.map((c, idx) => {
                const isSelected = c.yawDeg === sensorYawDeg && c.pitchDeg === sensorPitchDeg;
                return (
                  <tr
                    key={`${c.yawDeg}_${c.pitchDeg}`}
                    onClick={() => onSelectPose(c.yawDeg, c.pitchDeg)}
                    className={`cursor-pointer transition-colors ${
                      isSelected
                        ? 'bg-[#c8924a]/16 text-[#f0ebe2]'
                        : 'text-[#d5cec2] hover:bg-[#ece7de]/[0.03]'
                    }`}
                  >
                    <td className="px-2.5 py-2 font-mono-tabular">
                      <span className="mr-1.5 text-[#8f877b]">{idx + 1}.</span>
                      <span>
                        {c.yawDeg >= 0 ? `+${c.yawDeg}°` : `${c.yawDeg}°`} / {c.pitchDeg}°
                      </span>
                      <span className="ml-1.5 text-[10px] text-[#847c70]">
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
                    <td className="px-2 py-2 text-right font-mono-tabular text-[#a59d90]">
                      +{(c.grazingGainFraction * 100).toFixed(1)}%
                    </td>
                    <td
                      className={`px-2.5 py-2 text-right font-mono-tabular font-semibold ${
                        idx === 0 ? 'text-[#7ec7a0]' : 'text-[#d5cec2]'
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
        <p className="text-[11px] leading-relaxed text-[#847c70]">
          说明：主动选角仅负责几何重采样规划，不替代模型识字。完全磨平石面经去趋势采样后仍维持零凹深并保持弃答。
        </p>
      </div>
    </div>
  );
};
