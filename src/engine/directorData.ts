import type { AgentEngineVersion, DirectorStep, ScenarioId } from './types';

/**
 * Generate a step-by-step Bounded Director (B6) acquisition & verification trace
 * faithfully mirroring stele3d/director.py + stele3d/agent.py for the chosen scenario and version.
 */
export function buildDirectorTrace(
  scenarioId: ScenarioId,
  version: AgentEngineVersion,
): DirectorStep[] {
  if (scenarioId === 'yuanmi_open_mesh') {
    return [
      {
        step: 1,
        phase: 'prime',
        actor: 'host',
        title: '六向概览初始化与网格哈希锁定',
        tool: 'boot_overview',
        summary: '对 999,999 面开放网格执行只读加载与六向正射概览采样，不修改输入三角面。',
        viewId: 'overview_front',
        renderMode: 'neutral',
        cameraYaw: 0,
        cameraPitch: 0,
        status: 'ok',
        evidenceBinding: {
          faceCount: 999999,
          sampleFaceId: 204811,
          barycentric: [0.341, 0.412],
          shaPrefix: '3d3bae774a16',
        },
      },
      {
        step: 2,
        phase: 'surface_identity',
        actor: 'host',
        title: '正反面同源判别与绕向锁定',
        tool: 'surface_identity.classify',
        summary:
          '比对 overview_front 与翻转后的 overview_back：共面比例 98.49%（20,689 / 21,007），正面绕向朝外率 99.78%，锁定 front 为主面、back 为叠影面。',
        viewId: 'overview_back',
        renderMode: 'neutral',
        cameraYaw: 180,
        cameraPitch: 0,
        status: 'ok',
        optimizedNote: '自动开启背面蓝灰叠影遮罩（slate mask），排除 102,388 叠影像素。',
      },
      {
        step: 3,
        phase: 'survey',
        actor: 'model',
        title: '主面（front_1_1）铭文精查与登记',
        tool: 'register_findings',
        summary: '在已送达的高清正面图上完成 12 个字位定位与面片重心绑定，证据通过率 100%（12/12）。',
        viewId: 'v0001',
        renderMode: 'relief_local',
        cameraYaw: 0,
        cameraPitch: 0,
        status: 'ok',
        evidenceBinding: {
          faceCount: 18420,
          sampleFaceId: 318944,
          barycentric: [0.295, 0.378],
          shaPrefix: '6f034fadb5ce',
        },
      },
      {
        step: 4,
        phase: 'survey',
        actor: 'guard',
        title: '背面镜像叠影拦截（防重复识读）',
        tool: 'assert_independent',
        summary:
          '模型尝试在 back_1_1 登记镜像文字时，宿主核验独立面片占比仅 12 / 102,400（0.01%），触发 OPPOSITE_SURFACE_ALIAS 拒绝写入，避免第二份虚假碑文。',
        viewId: 'v0002',
        renderMode: 'neutral',
        cameraYaw: 180,
        cameraPitch: 0,
        status: 'rejected_guarded',
      },
      {
        step: 5,
        phase: 'finish',
        actor: 'host',
        title: '终态结算与审计归档',
        tool: 'finish',
        summary:
          'front_1_1 确认为 text，back_1_1 诚实标记为 unresolved（独立面片不足），最终状态 surveyed_with_unresolved，零镜像重复登记。',
        viewId: 'v0001',
        renderMode: 'raking_light',
        cameraYaw: 14,
        cameraPitch: -6,
        status: 'ok',
      },
    ];
  }

  const isErased = scenarioId === 'erased_control';
  const isOpt = version === 'optimized';

  const steps: DirectorStep[] = [
    {
      step: 1,
      phase: 'prime',
      actor: 'host',
      title: '宿主拍摄主面三模态几何证据',
      tool: 'director_host(prime)',
      summary:
        '宿主锁定 front_1_1 区域，原网格正射重采样 768px 的 relief_local、rubbing 与 validity 三图，建立深度与三角面账本。',
      viewId: 'v0001',
      renderMode: 'relief_local',
      cameraYaw: 0,
      cameraPitch: 0,
      status: 'ok',
      evidenceBinding: {
        faceCount: 460800,
        sampleFaceId: 42180,
        barycentric: [0.28, 0.31],
        shaPrefix: '9a4f8c12e0b1',
      },
    },
    {
      step: 2,
      phase: 'survey',
      actor: 'model',
      title: '首轮正面字位定位与阅读方向判别',
      tool: 'register_findings',
      summary:
        '模型登记 15 个字位（14 字清晰识读，第 7 字「讓」标为遮挡未知 null，第 6 字「收」因被遮挡石片完全覆盖而首轮遗漏）。宿主按几何聚类排定竖排右起顺序。',
      viewId: 'v0001',
      renderMode: 'height_layered',
      cameraYaw: 0,
      cameraPitch: 0,
      status: 'ok',
      evidenceBinding: {
        faceCount: 24910,
        sampleFaceId: 89335,
        barycentric: [0.41, 0.27],
        shaPrefix: 'b31c77d0a489',
      },
    },
    {
      step: 3,
      phase: 'prepare_grid',
      actor: 'host',
      title: '规则字阵空格几何提议（补回遗漏字位）',
      tool: 'proposals.grid_gaps',
      summary:
        '宿主检测到 4×4 规则网格占位率 93.75%（≥72% 阈值），自动提出被四邻字位夹住的内部空格候选 gap0003_1（对应遗漏的第 6 字位），仅作候选不填字。',
      viewId: 'gap0003_1',
      renderMode: 'height_layered',
      cameraYaw: 0,
      cameraPitch: 0,
      focusRect: [515, 318, 688, 480],
      glyphId: 'g_00006',
      status: 'ok',
    },
    {
      step: 4,
      phase: 'gap',
      actor: 'model',
      title: '空格候选复核并转入斜视取证队列',
      tool: 'assess_gap',
      summary:
        '模型查看 gap0003_1 确认存在橙色近层遮挡，标记 unresolved + null；宿主验证前景分离后将其自动排入斜视槽位队列。',
      viewId: 'gap0003_1',
      renderMode: 'height_layered',
      cameraYaw: 0,
      cameraPitch: 0,
      focusRect: [515, 318, 688, 480],
      glyphId: 'g_00006',
      status: 'ok',
    },
    {
      step: 5,
      phase: 'prepare_slots',
      actor: 'host',
      title: isOpt
        ? '曲面去趋势前景分离 + 粗到细主动视角规划'
        : '全局平面前景门控检验（曲面受限）',
      tool: isOpt ? 'director.slot_views (detrended + 2-stage)' : 'director.slot_views (flat gate)',
      summary: isOpt
        ? '优化版检测到曲碑弧度后启用 base_z 去趋势局部基面门控（通过稳定度检验），经 64px→112px 两阶段主动选角锁定 yaw +40° / -40°（省 37% 预览像素），并回投基面深度带裁剪遮挡片。'
        : '基线版 foreground_base 仅检查整幅原始深度 p55−p12 ≤ 4·pitch；受曲碑弧度影响直接返回 None，导致遮挡槽位无法触发自动斜视绕拍！',
      viewId: 'slot0005_g_00006_1',
      renderMode: 'relief_local',
      cameraYaw: isOpt ? 40 : 0,
      cameraPitch: 0,
      focusRect: [495, 305, 695, 690],
      glyphId: 'g_00006',
      status: isOpt ? 'optimized_gain' : 'unresolved',
      baselineNote: '曲碑深度跨度超过 4·pitch，前景分离门控误拒，两处遮挡字位保留未解决。',
      optimizedNote: '去趋势残差 (z − base_z) 通过门控，两阶段选角节省 37% 预览算力并精准命中 +40° 绕拍角。',
    },
    {
      step: 6,
      phase: 'slot',
      actor: 'model',
      title: isOpt
        ? isErased
          ? '斜视槽位盲验：证实无刻痕并诚实弃答'
          : '斜视绕拍复核：补回「收」「讓」并精确绑定面片'
        : '遮挡字位跳过（无斜视证据送达）',
      tool: 'read_slot',
      summary: isOpt
        ? isErased
          ? '在 yaw +40° 绕拍局部图中，原被挡碑面清晰可见但无任何刻痕凹槽；模型诚实提交 observed_text: null（2/2 正确弃答，零上下文幻觉补字）。'
          : '在 yaw +40° 绕拍去遮挡图中清晰读出「收」「讓」二字，字框直接绑定斜视原生三角面与重心坐标，16/16 全字对齐准确！'
        : '因上一阶段未能生成斜视槽位证据，模型无法验证遮挡区内容，仅完成 14/16 定位字位。',
      viewId: isOpt ? 'slot0005_g_00006_1' : 'v0001',
      renderMode: 'relief_local',
      cameraYaw: isOpt ? 40 : 0,
      cameraPitch: 0,
      focusRect: [515, 315, 688, 685],
      glyphId: 'g_00006',
      status: isOpt ? (isErased ? 'ok' : 'optimized_gain') : 'unresolved',
      evidenceBinding: isOpt
        ? {
            faceCount: isErased ? 0 : 3938,
            sampleFaceId: 136490,
            barycentric: [0.352, 0.418],
            shaPrefix: 'e49210c78b2a',
          }
        : undefined,
    },
    {
      step: 7,
      phase: 'verify_gap',
      actor: 'host',
      title: '缺面空洞原生网格反证（verify_gap）',
      tool: 'verify_gap + hole_candidates',
      summary: isOpt
        ? '面积降序排列核心空洞矩形并预过滤退化三角面，在原网格 460,800 面内确认封闭空洞无遗漏细长三角面，确认为真实缺面候选 d_0001（IoU 0.884）。'
        : '扫描原网格封闭空洞，确认 d_0001 为真实缺面候选（IoU 0.876）。',
      viewId: 'v0001',
      renderMode: 'validity',
      cameraYaw: 0,
      cameraPitch: 0,
      focusRect: [780, 810, 950, 955],
      damageId: 'd_0001',
      status: 'ok',
    },
    {
      step: 8,
      phase: 'fracture',
      actor: 'model',
      title: '独立裂槽通道复核与确认',
      tool: 'narrow_grooves → register_damage',
      summary: isOpt
        ? 'narrow_grooves 抑制字框并采用折线重合度 NMS 提取纵斜细裂纹，94% 截面支持连续凹槽，模型确认登记 d_0002（suspected_crack，IoU 0.642）。'
        : '基线版提取细裂纹候选并登记 d_0002（IoU 0.347）。',
      viewId: 'v0001',
      renderMode: 'raking_light',
      cameraYaw: -18,
      cameraPitch: 4,
      focusRect: [210, 150, 355, 845],
      damageId: 'd_0002',
      status: isOpt ? 'optimized_gain' : 'ok',
    },
    {
      step: 9,
      phase: 'prepare_spall',
      actor: 'host',
      title: isOpt ? '新增浅层剥落独立通道召回' : '浅层剥落缺失（无独立通道）',
      tool: isOpt ? 'proposals.shallow_spall_candidates' : 'skipped (not implemented)',
      summary: isOpt
        ? '新通道在字框外检出 >3.5σ 宽浅凹陷盆地（排除细长裂纹与字符笔画），输出凸包提案 d_0003（IoU 0.718），将复合损伤召回率从 2/3 提升至 3/3。'
        : '基线版本仅分离了缺面空洞与细裂槽，底部浅剥落区未被提议，损伤召回存在盲区。',
      viewId: 'v0001',
      renderMode: 'relief_local',
      cameraYaw: 8,
      cameraPitch: -12,
      focusRect: [360, 840, 575, 965],
      damageId: 'd_0003',
      status: isOpt ? 'optimized_gain' : 'unresolved',
    },
    {
      step: 10,
      phase: 'finish',
      actor: 'host',
      title: '有界取证队列结算与溯源账本导出',
      tool: 'finish',
      summary: isOpt
        ? isErased
          ? '完成 6/6 面有界调查：未擦除 14/14 准确，擦除 2/2 诚实弃答，3/3 损伤通道精确绑定原网格面片，预览计算节省 37%。'
          : '完成 6/6 面有界调查：16/16 字位全对齐（含 2 字曲面绕拍恢复）、顺序准确率 100%、3/3 损伤实例过阈值、零越界重拍。'
        : '基线完成队列结算，但曲碑前景门控误拒导致遮挡字位未恢复，且漏检浅剥落实例。',
      viewId: 'v0001',
      renderMode: 'raking_light',
      cameraYaw: 22,
      cameraPitch: -8,
      status: isOpt ? 'ok' : 'unresolved',
    },
  ];

  return steps;
}

export interface BenchmarkRow {
  module: string;
  metric: string;
  baseline: string;
  optimized: string;
  delta: string;
  source: string;
}

export const OPTIMIZATION_BENCHMARKS: BenchmarkRow[] = [
  {
    module: 'director.py · foreground_base',
    metric: '曲碑遮挡槽位绕拍触发率 (--challenge-curved)',
    baseline: '0% (平面门控误拒)',
    optimized: '100% (base_z 去趋势)',
    delta: '+100% 曲面恢复',
    source: 'curved_occluded 合成曲碑回归',
  },
  {
    module: 'active_view.py · nominate',
    metric: '单次主动选角内部光栅预览像素量',
    baseline: '91,904 px (7×112)',
    optimized: '57,856 px (64→112)',
    delta: '−37.1% 算力开销',
    source: '2-Stage Coarse-to-Fine 选角',
  },
  {
    module: 'active_view.py · score',
    metric: '同恢复率下的视角正交清晰度权重',
    baseline: '仅角度线性罚项',
    optimized: 'cos(yaw)·cos(pitch) 加权',
    delta: '优先避免掠射畸变',
    source: '斜视透视缩短补偿',
  },
  {
    module: 'proposals.py · shallow_spall',
    metric: '复合损伤实例召回（缺面+裂纹+浅剥落）',
    baseline: '2 / 3 (IoU≥0.50)',
    optimized: '3 / 3 (IoU≥0.50)',
    delta: '+1 独立剥落通道',
    source: 'seed 181452 复合损伤套件',
  },
  {
    module: 'proposals.py · narrow_grooves',
    metric: '近邻/交叉细裂纹去重策略',
    baseline: '粗质心距离阈值',
    optimized: '双向折线中位距 NMS',
    delta: '防止交叉裂纹误抑制',
    source: '窄槽多候选几何去重',
  },
  {
    module: 'verify_gap.py · verify_gap',
    metric: '原网格空洞反证退化面预剪枝与面积优先',
    baseline: '行序矩形 + 逐面裁剪',
    optimized: '面积降序 + 退化面过滤',
    delta: '更早命中反例证人',
    source: 'seed 1723 288 组压力网格',
  },
];

// Grounded real experiment numbers directly from docs/ACTIVE_VIEW.md, docs/BOUNDED_DIRECTOR.md, docs/experiments/gap_verification_seed1723.json
export const REPO_EMPIRICAL_ACTIVE_VIEW = [
  { strategy: '固定正射放大 (0°, 0°)', hitRate: 0.0, note: '完全被前景碎石遮挡' },
  { strategy: '固定俯仰 (0°, +40°)', hitRate: 61.27, note: '纵向偏转局部受阻' },
  { strategy: '随机 6 视角期望', hitRate: 78.36, note: '方差大、不稳定' },
  { strategy: '固定偏航 (+40°, 0°)', hitRate: 87.5, note: '偏置侧失效' },
  { strategy: '几何主动选角 (Stele3D)', hitRate: 99.83, note: '8/8 场景双字 ≥90%' },
  { strategy: '事后真值最优角 (Oracle)', hitRate: 100.0, note: '不可用上界参考' },
];

export const REPO_EMPIRICAL_GAP_PROBE = [
  { arm: '主视图单次光栅 (primary)', caught: 0, total: 226, ms: 0.0 },
  { arm: '2× 放大重采样 (aligned_2x)', caught: 81, total: 226, ms: 57.8 },
  { arm: '4× 放大重采样 (aligned_4x)', caught: 111, total: 226, ms: 96.0 },
  { arm: '四向斜视 4× (four_oblique_4x)', caught: 148, total: 226, ms: 1162.7 },
  { arm: '8× 放大重采样 (aligned_8x)', caught: 152, total: 226, ms: 274.1 },
  { arm: '原生网格直接反证 (source_probe)', caught: 226, total: 226, ms: 252.9 },
];
