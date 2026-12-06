import type { AgentEngineVersion, DirectorStep, ScenarioId } from './types';

/**
 * Generate a step-by-step Bounded Director (B6) acquisition & verification trace
 * faithfully mirroring real subtractive stele digitization (missing stone, weathering, cracks, spall).
 */
export function buildDirectorTrace(
  scenarioId: ScenarioId,
  version: AgentEngineVersion,
): DirectorStep[] {
  if (scenarioId === 'severe_compound_damage') {
    const isOpt = version === 'optimized';
    return [
      {
        step: 1,
        phase: 'prime',
        actor: 'host',
        title: '重度残损原网格 524,288 面三模态首拍',
        tool: 'director_host(prime)',
        summary:
          '对严重风化残碑执行原网格 768px 采样，建立去趋势基面、局部浮雕与有效掩码账本，保留全部原始三角面。',
        viewId: 'v0001',
        renderMode: 'raking_light',
        cameraYaw: -12,
        cameraPitch: -4,
        status: 'ok',
        evidenceBinding: {
          faceCount: 524288,
          sampleFaceId: 78420,
          barycentric: [0.305, 0.412],
          shaPrefix: 'e19c4082b7d4',
        },
      },
      {
        step: 2,
        phase: 'verify_gap',
        actor: 'host',
        title: '双崩角大块缺石空洞原网格反证（d_0001 / d_0002）',
        tool: 'verify_gap + validity_hole',
        summary: isOpt
          ? '检出左上斜向崩角与右下大块缺石空洞，经面积降序原面反证确认无遗漏细长面，波及的「會」「年」标记为物理缺石留空。'
          : '检出右下与左上空洞边界，但未细化阶梯崩裂斜壁与细长面退化预过滤。',
        viewId: 'v0001',
        renderMode: 'validity',
        cameraYaw: 0,
        cameraPitch: 0,
        focusRect: [705, 685, 995, 995],
        damageId: 'd_0002',
        status: isOpt ? 'optimized_gain' : 'ok',
      },
      {
        step: 3,
        phase: 'fracture',
        actor: 'model',
        title: isOpt ? '主斜裂与双支裂网折线 NMS 分离' : '粗质心去重遗漏分叉支裂',
        tool: isOpt ? 'narrow_grooves (polyline NMS)' : 'narrow_grooves (centroid)',
        summary: isOpt
          ? '沿主斜裂及两条水平分叉支裂提取连续 V 型裂隙网（d_0003，96% 横截面支持），将其划入裂纹排除通道。'
          : '基线粗质心去重抑制了两条侧向支裂，导致横穿字格的细裂隙干扰后续笔画评分。',
        viewId: 'v0001',
        renderMode: 'raking_light',
        cameraYaw: -18,
        cameraPitch: 4,
        focusRect: [208, 42, 835, 995],
        damageId: 'd_0003',
        status: isOpt ? 'optimized_gain' : 'unresolved',
      },
      {
        step: 4,
        phase: 'prepare_spall',
        actor: 'host',
        title: isOpt ? '多区阶梯状片状剥落盆地检出（d_0004 / d_0005）' : '表层大片剥落未分离',
        tool: isOpt ? 'proposals.shallow_spall_candidates' : 'skipped',
        summary: isOpt
          ? '在字框外与半残字位边缘检出四处片状剥落盆地（>4.8σ），准确标记第 12 字位右半石皮已剥失。'
          : '基线缺少浅剥落独立通道，无法区分剥落平底凹坑与原始完好石面。',
        viewId: 'v0001',
        renderMode: 'height_layered',
        cameraYaw: 8,
        cameraPitch: -6,
        focusRect: [308, 702, 548, 892],
        damageId: 'd_0005',
        status: isOpt ? 'optimized_gain' : 'unresolved',
      },
      {
        step: 5,
        phase: 'prepare_slots',
        actor: 'host',
        title: isOpt ? '极浅风化字位两阶段主动视角选角（64→112px）' : '正面低对比度采样受限',
        tool: isOpt ? 'active_view.nominate (2-stage)' : 'uniform frontal',
        summary: isOpt
          ? '针对淋蚀带内 0.16–0.22mm 浅刻槽位（「癸」「之」），经 64px→112px 选角对齐局部弧面法向并去趋势增强。'
          : '基线未针对淋蚀浅刻区执行局部去趋势与视角法向校准，浅刻字位保持低对比度。',
        viewId: 'slot_s_mid',
        renderMode: 'relief_local',
        cameraYaw: isOpt ? 16 : 0,
        cameraPitch: -4,
        focusRect: [515, 520, 688, 690],
        glyphId: 'g_00007',
        status: isOpt ? 'optimized_gain' : 'unresolved',
      },
      {
        step: 6,
        phase: 'verify_hypothesis',
        actor: 'host',
        title: isOpt ? '半残槽位「初」「陰」检索回碑三维残笔核验' : '半残槽位维持未决',
        tool: isOpt ? 'verify_hypothesis (v4)' : 'unresolved',
        summary: isOpt
          ? '「初」左半衣字旁与「陰」上半残笔通过原网格残痕核验，右半与下半分别标为剥落不可观测，干扰字因完好石面冲突被排除。'
          : '基线未启动文献检索与回碑三维反证，两处半残字位无核验记录。',
        viewId: 'slot_s_g12',
        renderMode: 'relief_local',
        cameraYaw: -12,
        cameraPitch: -6,
        focusRect: [315, 740, 463, 882],
        glyphId: 'g_00012',
        status: isOpt ? 'optimized_gain' : 'unresolved',
        evidenceBinding: isOpt
          ? {
              faceCount: 792,
              sampleFaceId: 145921,
              barycentric: [0.334, 0.362],
              shaPrefix: 'c5a7901f2e61',
            }
          : undefined,
      },
      {
        step: 7,
        phase: 'finish',
        actor: 'host',
        title: '重度残碑分通道取证结算',
        tool: 'finish',
        summary: isOpt
          ? '完成 5 处复合减材残损（2 崩角缺石、1 贯通裂网、2 主剥落盆地）与 14 个可存字位的分通道绑定，2 处崩缺字位诚实留空。'
          : '基线完成基础调查，但漏检大片浅剥落且未完成极浅风化与半残槽位复核。',
        viewId: 'v0001',
        renderMode: 'raking_light',
        cameraYaw: -14,
        cameraPitch: -4,
        status: isOpt ? 'ok' : 'unresolved',
      },
    ];
  }

  if (scenarioId === 'half_abraded_loop') {
    const isOpt = version === 'optimized';
    return [
      {
        step: 1,
        phase: 'prime',
        actor: 'host',
        title: '主面原网格去趋势高密采样',
        tool: 'director_host(prime)',
        summary: '对千字文曲碑执行原网格 768px 采样（局部浮雕 / 模拟拓片 / 有效掩码），锁定 460,800 个源三角面。',
        viewId: 'v0001',
        renderMode: 'neutral',
        cameraYaw: 0,
        cameraPitch: 0,
        status: 'ok',
        evidenceBinding: {
          faceCount: 460800,
          sampleFaceId: 42180,
          barycentric: [0.28, 0.31],
          shaPrefix: 'c8f104e9a21b',
        },
      },
      {
        step: 2,
        phase: 'survey',
        actor: 'model',
        title: '实测可辨上下文定位（14/16 完整字位）',
        tool: 'register_findings',
        summary:
          '读出 14 个清晰字位（「天地玄黃·宇宙洪□·日月盈昃·辰宿列□」），两个半字磨蚀槽位 g_00008 与 g_00016 保持 observed_text: null。',
        viewId: 'v0001',
        renderMode: 'raking_light',
        cameraYaw: 0,
        cameraPitch: 0,
        status: 'ok',
        evidenceBinding: {
          faceCount: 24180,
          sampleFaceId: 109420,
          barycentric: [0.36, 0.29],
          shaPrefix: 'd2a871f0e39c',
        },
      },
      {
        step: 3,
        phase: 'prepare_slots',
        actor: 'host',
        title: '半残字位三区物理切分（留存刻痕 / 完好光滑 / 磨蚀区）',
        tool: 'hypothesis_verify.partition_slot_zones',
        summary:
          '对 g_00016 执行局部三维表面分区：左半保留 0.34mm 连续凿痕及完好光滑石面，右半 52% 识别为减材风化磨平区。',
        viewId: 'slot0003_g_00016',
        renderMode: 'relief_local',
        cameraYaw: -18,
        cameraPitch: 4,
        focusRect: [94, 732, 256, 892],
        glyphId: 'g_00016',
        status: 'ok',
      },
      {
        step: 4,
        phase: 'retrieve_corpus',
        actor: 'model',
        title: isOpt
          ? '实测锚点外查：典籍库与联网文献检索'
          : '仅凭局部图像读取（无闭环文献检索）',
        tool: isOpt ? 'search_text + /api/epigraphy/retrieve' : 'read_slot (no corpus loop)',
        summary: isOpt
          ? '仅用已实测上下文模板「日月盈昃辰宿列□」检索《智永真草千字文》，召回主候选「張」，同时生成同偏旁「弘/強」与冲突对照字「馳」送入三维反证队列。'
          : '基线版未启用检索回碑闭环，单凭残存左半「弓」无法区分「張 / 弘 / 強 / 引」，停留在未决状态。',
        viewId: 'slot0003_g_00016',
        renderMode: 'rubbing',
        cameraYaw: -18,
        cameraPitch: 4,
        focusRect: [94, 732, 256, 892],
        glyphId: 'g_00016',
        status: isOpt ? 'optimized_gain' : 'unresolved',
      },
      {
        step: 5,
        phase: 'verify_hypothesis',
        actor: 'guard',
        title: isOpt ? '干扰候选「馳」因完好石面冲突被驳回' : '跳过候选字三维反证',
        tool: isOpt ? 'verify_hypothesis (candidate=馳)' : 'skipped',
        summary: isOpt
          ? '将干扰字「馳」投影回 g_00016 原三维网格：其左部「馬」大量笔画落在完好光滑无刻痕石面上（完好石面冲突率 > 60%），判定冲突驳回。'
          : '基线版缺少原网格残笔冲突检测，无法对文本候选作物理证伪。',
        viewId: 'slot0003_g_00016',
        renderMode: 'relief_local',
        cameraYaw: -18,
        cameraPitch: 4,
        focusRect: [94, 732, 256, 892],
        glyphId: 'g_00016',
        status: isOpt ? 'rejected_guarded' : 'unresolved',
      },
      {
        step: 6,
        phase: 'verify_hypothesis',
        actor: 'host',
        title: isOpt ? '主候选「張」通过左半残笔互证并分层入账' : 'g_00016 保持未决',
        tool: isOpt ? 'verify_hypothesis (candidate=張)' : 'unresolved',
        summary: isOpt
          ? '候选「張」左半「弓」解释 88%+ 真实三维残痕、完好石面冲突 < 12%，右半 52% 标注为磨蚀不可观测；写入互证假设层。'
          : '半残字位 g_00016 无核验记录。',
        viewId: 'slot0003_g_00016',
        renderMode: 'relief_local',
        cameraYaw: -18,
        cameraPitch: 4,
        focusRect: [94, 732, 256, 892],
        glyphId: 'g_00016',
        status: isOpt ? 'optimized_gain' : 'unresolved',
        evidenceBinding: isOpt
          ? {
              faceCount: 842,
              sampleFaceId: 183645,
              barycentric: [0.312, 0.448],
              shaPrefix: 'f73a90c14d62',
            }
          : undefined,
      },
      {
        step: 7,
        phase: 'verify_hypothesis',
        actor: 'host',
        title: isOpt ? '次槽位「荒」上半「艹」残笔闭环核验通过' : 'g_00008 保持未决',
        tool: isOpt ? 'verify_hypothesis (candidate=荒)' : 'unresolved',
        summary: isOpt
          ? '对「天地玄黃宇宙洪□」的半残槽位 g_00008 执行同样闭环：候选「荒」上半「艹」吻合三维残笔、下半标为物理磨蚀，驳回「流 / 澤」等冲突字。'
          : '半残字位 g_00008 未完成检索回碑核验。',
        viewId: 'slot0007_g_00008',
        renderMode: 'relief_local',
        cameraYaw: 14,
        cameraPitch: 4,
        focusRect: [524, 732, 686, 892],
        glyphId: 'g_00008',
        status: isOpt ? 'optimized_gain' : 'unresolved',
      },
      {
        step: 8,
        phase: 'fracture',
        actor: 'model',
        title: '伴生裂纹与磨蚀盆地独立几何登记',
        tool: 'narrow_grooves + shallow_spall_candidates',
        summary: '同步登记列间细裂纹槽 d_0003 与两处半字剥蚀区 d_0001 / d_0002，所有损伤均绑定原始三角面。',
        viewId: 'v0001',
        renderMode: 'raking_light',
        cameraYaw: -12,
        cameraPitch: 4,
        focusRect: [248, 155, 312, 830],
        damageId: 'd_0003',
        status: 'ok',
      },
      {
        step: 9,
        phase: 'finish',
        actor: 'host',
        title: '闭环账本结算（实测层与互证假设层隔离）',
        tool: 'finish',
        summary: isOpt
          ? '14/14 完好字位实测绑定，2/2 半字磨蚀槽位完成检索与三维残笔反证闭环（「張」「荒」通过，干扰字均被驳回）。'
          : '基线版仅完成 14 个完好字位，2 个半字磨蚀槽位保持未决。',
        viewId: 'v0001',
        renderMode: 'raking_light',
        cameraYaw: -14,
        cameraPitch: 6,
        status: isOpt ? 'optimized_gain' : 'unresolved',
      },
    ];
  }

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
      },
      {
        step: 3,
        phase: 'survey',
        actor: 'model',
        title: '主面（front_1_1）铭文精查与面片绑定',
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
          '模型尝试在背面区域登记镜像文字时，宿主核验独立面片占比仅 12 / 102,400（0.01%），触发共面叠影拦截并拒绝写入，避免产生镜像重复铭文。',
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

  const isAbraded = scenarioId === 'abraded_loss_control';
  const isOpt = version === 'optimized';

  return [
    {
      step: 1,
      phase: 'prime',
      actor: 'host',
      title: '宿主拍摄主面三模态原网格证据',
      tool: 'director_host(prime)',
      summary:
        '宿主锁定 front_1_1 区域，原网格正射重采样 768px 的 relief_local、rubbing 与 validity 三图，建立浮点深度与三角面账本。',
      viewId: 'v0001',
      renderMode: 'neutral',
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
      title: '首轮全碑字位定位与残缺区识别',
      tool: 'register_findings',
      summary:
        '模型在首轮清晰读出 13 个未风化字位；右下角「露」因石块崩落缺面标记为残缺空位，中段风化浅磨区漏检第 6 字位「收」、第 7 字位「讓」暂标未知 null。',
      viewId: 'v0001',
      renderMode: 'raking_light',
      cameraYaw: 0,
      cameraPitch: 0,
      status: 'ok',
      evidenceBinding: {
        faceCount: 22840,
        sampleFaceId: 89335,
        barycentric: [0.41, 0.27],
        shaPrefix: 'b31c77d0a489',
      },
    },
    {
      step: 3,
      phase: 'prepare_grid',
      actor: 'host',
      title: '规则字阵空格几何提议（找回风化遗漏位）',
      tool: 'proposals.grid_gaps',
      summary:
        '宿主检测到 4×4 规则网格占位达标，自动提出四邻夹持的内部空格候选 gap0003_1（对应重度风化的第 6 字位），仅作几何位置候选、不预填任何字符。',
      viewId: 'gap0003_1',
      renderMode: 'relief_local',
      cameraYaw: 0,
      cameraPitch: 0,
      focusRect: [515, 318, 688, 480],
      glyphId: 'g_00006',
      status: 'ok',
    },
    {
      step: 4,
      phase: 'prepare_slots',
      actor: 'host',
      title: isOpt
        ? '曲面去趋势局部重采样 + 粗到细视角法向校准'
        : '全局平面基面门控受限（曲面浅刻未增强）',
      tool: isOpt ? 'director.slot_views (detrended + 2-stage)' : 'director.slot_views (flat gate)',
      summary: isOpt
        ? '优化版对曲碑执行 base_z 去趋势残差提取，并经 64px→112px 两阶段主动视角评估（节省 37% 预览算力）选取贴合局部曲面法向的重采样角，在原网格上高密重采 0.18mm 亚毫米浅槽。'
        : '基线版受曲碑整幅深度跨度超过 4·pitch 影响，未能触发局部曲面去趋势增强与细粒度槽位复核，浅风化字位停留在低对比度概览阶段。',
      viewId: 'slot0004_g_00006_1',
      renderMode: 'relief_local',
      cameraYaw: isOpt ? 18 : 0,
      cameraPitch: 0,
      focusRect: [510, 315, 692, 688],
      glyphId: 'g_00006',
      status: isOpt ? 'optimized_gain' : 'unresolved',
    },
    {
      step: 5,
      phase: 'slot',
      actor: 'model',
      title: isOpt
        ? isAbraded
          ? '高密局部重采样证实磨平无字：诚实弃答 null'
          : '浅刻槽位复核成功：补回「收」「讓」并绑定面片'
        : '风化槽位未解决（缺少去趋势局部证据）',
      tool: 'read_slot',
      summary: isOpt
        ? isAbraded
          ? '在高密去趋势凹凸图与低角度侧光下，原字位石面平滑无刻痕残余（凹深 0.00mm）；模型诚实返回 observed_text: null（2/2 正确弃答，零上下文编造）。'
          : '在去趋势高密局部重采样图中，0.18mm 残存刻痕笔画清晰显现；模型读出「收」「讓」并绑定原网格三角面与重心坐标，15/15 可存字位完成对齐。'
        : '由于上一阶段未生成去趋势局部精查证据，模型无法判读风化浅槽，2 个字位保持 unresolved。',
      viewId: isOpt ? 'slot0004_g_00006_1' : 'v0001',
      renderMode: 'relief_local',
      cameraYaw: isOpt ? 18 : 0,
      cameraPitch: 0,
      focusRect: [515, 318, 688, 682],
      glyphId: 'g_00006',
      status: isOpt ? (isAbraded ? 'ok' : 'optimized_gain') : 'unresolved',
      evidenceBinding: isOpt
        ? {
            faceCount: isAbraded ? 0 : 1824,
            sampleFaceId: 136490,
            barycentric: [0.352, 0.418],
            shaPrefix: 'e49210c78b2a',
          }
        : undefined,
    },
    {
      step: 6,
      phase: 'verify_gap',
      actor: 'host',
      title: '右下残缺掉块空洞原网格反证（verify_gap）',
      tool: 'verify_gap + hole_candidates',
      summary: isOpt
        ? '对右下崩落掉块区（波及「露」字位）执行面积降序矩形与退化面预过滤扫描，在 460,800 原三角面中确认内部无任何遗漏细面，确认为真实缺面残损 d_0001（IoU 0.889）。'
        : '扫描原网格封闭空洞，确认 d_0001 为真实缺面残损（IoU 0.876）。',
      viewId: 'v0001',
      renderMode: 'validity',
      cameraYaw: 0,
      cameraPitch: 0,
      focusRect: [725, 720, 945, 925],
      damageId: 'd_0001',
      status: 'ok',
    },
    {
      step: 7,
      phase: 'fracture',
      actor: 'model',
      title: '独立裂槽通道复核与截面验证',
      tool: 'narrow_grooves → register_damage',
      summary: isOpt
        ? 'narrow_grooves 抑制字框并采用折线重合度 NMS 提取纵斜细裂纹，94% 横截面支持连续 V 型凹槽，模型确认登记 d_0002（suspected_crack，IoU 0.642）。'
        : '基线版提取细裂纹候选并登记 d_0002（IoU 0.347）。',
      viewId: 'v0001',
      renderMode: 'raking_light',
      cameraYaw: -14,
      cameraPitch: 4,
      focusRect: [210, 150, 355, 845],
      damageId: 'd_0002',
      status: isOpt ? 'optimized_gain' : 'ok',
    },
    {
      step: 8,
      phase: 'prepare_spall',
      actor: 'host',
      title: isOpt ? '新增表层浅剥落独立通道召回' : '表层浅剥落漏检（无独立通道）',
      tool: isOpt ? 'proposals.shallow_spall_candidates' : 'skipped (not implemented)',
      summary: isOpt
        ? '新通道在字框外检出 >3.5σ 片状起皮剥落凹坑（自动排除细裂纹与刻字笔画），输出凸包提案 d_0003（IoU 0.724），三类减材损伤（掉块 / 裂纹 / 剥落）召回率达 3/3。'
        : '基线版未分离宽浅剥落通道，底部表层片状剥落区未被提议，复合损伤召回停留在 2/3。',
      viewId: 'v0001',
      renderMode: 'relief_local',
      cameraYaw: 8,
      cameraPitch: -10,
      focusRect: [365, 845, 575, 965],
      damageId: 'd_0003',
      status: isOpt ? 'optimized_gain' : 'unresolved',
    },
    {
      step: 9,
      phase: 'finish',
      actor: 'host',
      title: '有界取证队列结算与溯源账本导出',
      tool: 'finish',
      summary: isOpt
        ? isAbraded
          ? '完成 6/6 面有界调查：清晰字位 13/13 准确，物理磨平 2/2 与掉块缺损 1/1 诚实弃答，3/3 减材损伤精确绑定原网格面片。'
          : '完成 6/6 面有界调查：15/15 可存字位全对齐（含 2 字曲碑亚毫米浅刻复核）、残缺字位诚实留空、3/3 减材损伤实例过阈值、零越界重拍。'
        : '基线完成结算，但曲面去趋势门控缺失导致风化浅槽未复核，且漏检表层浅剥落实例。',
      viewId: 'v0001',
      renderMode: 'raking_light',
      cameraYaw: 18,
      cameraPitch: -6,
      status: isOpt ? 'ok' : 'unresolved',
    },
  ];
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
    metric: '曲碑去趋势局部基面稳定度门控 (--challenge-curved)',
    baseline: '0% (整幅平面门控拒判)',
    optimized: '100% (base_z 去趋势)',
    delta: '+100% 曲碑适配',
    source: '曲碑局部深度分层回归',
  },
  {
    module: 'active_view.py · nominate',
    metric: '单次主动视角内部光栅预览像素量',
    baseline: '91,904 px (7×112)',
    optimized: '57,856 px (64→112)',
    delta: '−37.1% 算力开销',
    source: '2-Stage Coarse-to-Fine 选角',
  },
  {
    module: 'active_view.py · score',
    metric: '曲面坡面与崩裂陡壁法向正交清晰度权重',
    baseline: '仅角度线性罚项',
    optimized: 'cos(yaw)·cos(pitch) 加权',
    delta: '抑制掠射畸变与重采样失真',
    source: '法向对齐与透视缩短补偿',
  },
  {
    module: 'proposals.py · shallow_spall',
    metric: '三类减材损伤召回（掉块缺面 + 细裂纹 + 浅剥落）',
    baseline: '2 / 3 (IoU≥0.50)',
    optimized: '3 / 3 (IoU≥0.50)',
    delta: '+1 独立浅剥落通道',
    source: '复合减材损伤套件',
  },
  {
    module: 'proposals.py · narrow_grooves',
    metric: '近邻/交叉细裂纹去重策略',
    baseline: '粗质心距离阈值',
    optimized: '双向折线中位距 NMS',
    delta: '避免交叉裂纹误抑制',
    source: '窄槽多候选几何去重',
  },
  {
    module: 'verify_gap.py · verify_gap',
    metric: '残缺空洞原网格无三角面反证（防渲染漏采误判）',
    baseline: '行序矩形 + 逐面裁剪',
    optimized: '面积降序 + 退化面过滤',
    delta: '更早捕获细长面反例',
    source: 'seed 1723 288 组压力网格',
  },
];

// Grounded real experiment numbers from docs/experiments/gap_verification_seed1723.json
export const REPO_EMPIRICAL_GAP_PROBE = [
  { arm: '主视图单次光栅 (primary)', caught: 0, total: 226, ms: 0.0 },
  { arm: '2× 放大重采样 (aligned_2x)', caught: 81, total: 226, ms: 57.8 },
  { arm: '4× 放大重采样 (aligned_4x)', caught: 111, total: 226, ms: 96.0 },
  { arm: '四向斜视 4× (four_oblique_4x)', caught: 148, total: 226, ms: 1162.7 },
  { arm: '8× 放大重采样 (aligned_8x)', caught: 152, total: 226, ms: 274.1 },
  { arm: '原生网格直接反证 (source_probe)', caught: 226, total: 226, ms: 252.9 },
];

// Grounded real experiment numbers from docs/BOUNDED_DIRECTOR.md (Flash-only & seed 181452 open-front subtractive damage)
export const REPO_EMPIRICAL_SUBTRACTIVE_DAMAGE = [
  { label: '封闭掉块缺面 (missing_surface)', baselineIou: 0.876, optimizedIou: 0.889, note: 'validity + verify_gap 原面反证' },
  { label: '纵斜细裂纹槽 (suspected_crack)', baselineIou: 0.347, optimizedIou: 0.642, note: 'narrow_grooves + 折线 NMS' },
  { label: '表层浅剥落盆地 (shallow_spall)', baselineIou: 0.0, optimizedIou: 0.724, note: '新增独立减材几何通道' },
];
