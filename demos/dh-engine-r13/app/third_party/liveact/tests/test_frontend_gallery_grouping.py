from pathlib import Path


ROOT = Path(__file__).parents[1]
SCRIPT = (ROOT / "static" / "experiment.js").read_text(encoding="utf-8")
HTML = (ROOT / "templates" / "index.html").read_text(encoding="utf-8")


def _function_source(name: str, next_name: str) -> str:
    start = SCRIPT.index(f"function {name}(")
    end = SCRIPT.index(f"function {next_name}(", start)
    return SCRIPT[start:end]


def test_matrix_exposes_sample_and_resolution_filters():
    assert 'id="matrixSampleSelect"' in HTML
    assert 'id="matrixResolutionSelect"' in HTML
    assert 'id="matrixGroupStatus"' in HTML
    controls = _function_source("bindMatrixControls", "replaceFilterOptions")
    assert '$("#matrixSampleSelect").addEventListener("change"' in controls
    assert '$("#matrixResolutionSelect").addEventListener("change"' in controls


def test_render_matrix_requires_full_clean_cohort_and_resolution():
    render = _function_source("renderMatrix", "createMatrixCard")
    assert "item.resolution === state.matrix.resolution" in render
    assert "comparisonCohortKey(item) === state.matrix.cohortKey" in render
    assert "item.sampleId === state.matrix.sampleId" not in render
    assert "matrixLatencyEvidence(item)" in render
    assert "const candidates = state.gallery.filter" in render
    assert "const playable = selectMatrixRepresentatives(candidates)" in render


def test_gallery_normalization_reads_identity_source_and_runtime_diagnostics():
    normalize = _function_source("normalizeGalleryItem", "latestEvidence")
    assert "raw.sample_id" in normalize
    assert "metrics.mask?.avatar_id" in normalize
    assert "raw.diff_scope" in normalize
    assert "raw.runtime_diagnostics" in normalize
    assert "source: firstString(raw.source)" in normalize


def test_generic_or_server_p95_cannot_override_formal_browser_ttff():
    browser = _function_source("browserTtffEvidence", "normalizeGalleryItem")
    normalize = _function_source("normalizeGalleryItem", "latestEvidence")
    assert "metrics.p95_ms" not in normalize
    assert "metrics.ttff_p95_ms" not in normalize
    assert "browserEvidence.formal ? browserEvidence.p95 : null" in normalize
    assert "browserMetric?.summary?.p95" in browser
    assert "warmupCount === 2" in browser
    assert "measuredCount === 20" in browser
    assert "warmupRunIds.length === 2" in browser
    assert "measuredRunIds.length === 20" in browser
    assert "measuredSamples.length === 20" in browser
    assert 'browserMetric?.unit === "ms"' in browser
    assert 'if (["F", "H"].includes(variant))' in browser


def test_all_journey_cards_have_one_comparable_ttff_ms_primary():
    assert HTML.count('<article class="variant-card') == 18
    assert HTML.count('data-role="ttff"') == 18
    assert HTML.count("浏览器 TTFF p95 ↓") == 18
    assert HTML.count('data-role="secondary"') == 18
    assert HTML.count("— ms") == 18
    assert "data-field=" not in HTML


def test_followup_and_transition_variants_use_the_right_preparation_policy():
    normalize = _function_source("normalizeGalleryItem", "latestEvidence")
    preparation = _function_source("requiresPreparation", "precomputesDenoiseStep")
    precompute = _function_source("precomputesDenoiseStep", "selectedFirstFrameAudioMode")
    assert "[A-Q]" in normalize
    assert "...FOLLOWUP_VARIANTS" in preparation
    assert "...TRANSITION_VARIANTS" in preparation
    assert "...TRANSITION_V2_VARIANTS" in preparation
    assert "...TRANSITION_V3_VARIANTS" in preparation
    assert '["F", "G", "H", "I", "M", "N", "O", "P", "Q"]' in precompute


def test_o_has_an_independent_card_and_live_selector():
    assert 'class="transition-experiments"' in HTML
    assert 'data-variant="O"' in HTML
    assert 'aria-label="O 专项指标"' in HTML
    assert '<option value="O">O · 首帧全图 → 紧凑 ROI</option>' in HTML
    assert "INDEPENDENT A · F · K · N · O COHORT" in HTML
    assert "O 不沿用冻结的 J–N 报告" in HTML


def test_journey_resolution_switch_updates_every_card_from_one_state_value():
    assert 'id="journeyResolutionSwitch"' in HTML
    assert 'data-resolution="256x416"' in HTML
    assert 'data-resolution="416x720"' in HTML
    controls = _function_source("bindJourneyControls", "updateJourneyResolutionControls")
    assert "state.journey.resolution = normalizeResolution(button.dataset.resolution)" in controls
    assert "updateVariantCards()" in controls
    update = _function_source("updateVariantCards", "updateJourneyCohortStatus")
    assert "const resolution = state.journey.resolution" in update
    assert "journeyLatencyEvidence(variant, resolution)" in update
    assert "journeyQualityEvidence(variant, resolution)" in update
    assert "resolutionBadge.textContent = `${resolution} px`" in update


def test_journey_uses_fixed_canonical_sources_and_legacy_audio_protocol():
    source = _function_source("journeySourceName", "journeyLatencyEvidence")
    evidence = _function_source("journeyLatencyEvidence", "journeyQualityEvidence")
    quality = _function_source("journeyQualityEvidence", "diagnosticLatencyEvidence")
    assert "benchmark-browser-r-${suffix}.json" in source
    assert "benchmark-browser-${suffix}.json" in source
    assert "benchmark-browser-followup-${suffix}.json" in source
    assert "benchmark-browser-transition-v2-${suffix}.json" in source
    assert "item.source === source" in evidence
    assert 'item.firstFrameAudioMode === "legacy-muted"' in evidence
    assert "item.formalBrowserBenchmark === true" in evidence
    assert "item.source === source" in quality
    assert 'item.quality?.source === "canonical-quality-followup.json"' in quality
    assert "qualityEvidence(exact)" in quality


def test_o_and_its_controls_use_only_the_independent_transition_sources():
    browser = _function_source("browserTtffEvidence", "normalizeGalleryItem")
    source = _function_source("journeySourceName", "journeyLatencyEvidence")
    transition = _function_source("transitionLatencyEvidence", "journeyQualityEvidence")
    quality = _function_source("journeyQualityEvidence", "diagnosticLatencyEvidence")
    secondary = _function_source("variantSecondaryMetrics", "renderSecondaryMetrics")
    assert 'const FOLLOWUP_VARIANTS = ["J", "K", "L", "M", "N"]' in SCRIPT
    assert 'const TRANSITION_VARIANTS = ["O"]' in SCRIPT
    assert 'const TRANSITION_COHORT_VARIANTS = ["A", "F", "K", "N", "O"]' in SCRIPT
    assert "TRANSITION_COHORT_VARIANTS.includes(variant)" in browser
    assert "transitionSourceName(resolution)" in source
    assert "benchmark-browser-transition-${suffix}.json" in source
    assert "TRANSITION_COHORT_VARIANTS.includes(variant)" in transition
    assert "item.source === source" in transition
    assert "item.formalBrowserBenchmark === true" in transition
    assert 'item.quality?.source === "canonical-quality-transition.json"' in quality
    assert 'const transitionN = transitionLatencyEvidence("N", resolution)' in secondary
    assert 'journeyLatencyEvidence("N", resolution)' not in secondary


def test_p_has_its_own_transition_v2_card_selector_and_sources():
    browser = _function_source("browserTtffEvidence", "normalizeGalleryItem")
    source = _function_source("journeySourceName", "journeyLatencyEvidence")
    transition_v2 = _function_source("transitionV2LatencyEvidence", "comparisonIdentity")
    quality = _function_source("journeyQualityEvidence", "diagnosticLatencyEvidence")
    assert 'class="transition-v2-experiments"' in HTML
    assert 'data-variant="P"' in HTML
    assert 'aria-label="P 专项指标"' in HTML
    assert '<option value="P">P · 首帧全图 → 边界条带 ROI v3</option>' in HTML
    assert "INDEPENDENT A · F · K · N · O · P COHORT" in HTML
    assert 'const TRANSITION_V2_VARIANTS = ["P"]' in SCRIPT
    assert 'const TRANSITION_V2_COHORT_VARIANTS = ["A", "F", "K", "N", "O", "P"]' in SCRIPT
    assert "TRANSITION_V2_COHORT_VARIANTS.includes(variant)" in browser
    assert "transitionV2SourceName(resolution)" in source
    assert "benchmark-browser-transition-v2-${suffix}.json" in source
    assert "TRANSITION_V2_COHORT_VARIANTS.includes(variant)" in transition_v2
    assert "item.source === source" in transition_v2
    assert "item.formalBrowserBenchmark === true" in transition_v2
    assert 'item.quality?.source === "canonical-quality-transition-v2.json"' in quality
    assert "transitionSourceName(resolution)" in source
    assert "不覆盖现有 O 卡" in HTML


def test_q_has_an_independent_transition_v3_card_and_strict_sources():
    browser = _function_source("browserTtffEvidence", "normalizeGalleryItem")
    source = _function_source("journeySourceName", "journeyLatencyEvidence")
    transition_v3 = _function_source("transitionV3LatencyEvidence", "journeyQualityEvidence")
    quality = _function_source("journeyQualityEvidence", "diagnosticLatencyEvidence")
    assert 'class="transition-v3-experiments"' in HTML
    assert 'data-variant="Q"' in HTML
    assert 'aria-label="Q 专项指标"' in HTML
    assert '<option value="Q">Q · 首帧全图 → 非矩形 latent token</option>' in HTML
    assert "INDEPENDENT A · F · K · N · O · P · Q COHORT" in HTML
    assert 'const TRANSITION_V3_VARIANTS = ["Q"]' in SCRIPT
    assert 'const TRANSITION_V3_COHORT_VARIANTS = ["A", "F", "K", "N", "O", "P", "Q"]' in SCRIPT
    assert "TRANSITION_V3_COHORT_VARIANTS.includes(variant)" in browser
    assert "transitionV3SourceName(resolution)" in source
    assert "benchmark-browser-transition-v3-${suffix}.json" in source
    assert "TRANSITION_V3_COHORT_VARIANTS.includes(variant)" in transition_v3
    assert "item.source === source" in transition_v3
    assert "item.formalBrowserBenchmark === true" in transition_v3
    assert 'item.quality?.source === "canonical-quality-transition-v3.json"' in quality
    assert "不会覆盖旧 O/P 卡" in HTML


def test_q_secondary_metrics_are_scoped_and_compare_only_v3_controls():
    secondary = _function_source("variantSecondaryMetrics", "renderSecondaryMetrics")
    start = secondary.index('if (variant === "Q")')
    end = secondary.index('return [metricRow("专项指标"', start)
    branch = secondary[start:end]
    assert 'transitionV3LatencyEvidence("P", resolution)' in branch
    assert 'transitionV3LatencyEvidence("O", resolution)' in branch
    assert "相对 P（transition-v3 同批）" in branch
    assert "相对 O（transition-v3 同批）" in branch
    assert "stage 0 全图不变" in branch
    assert "required / compiled bucket / padding" in branch
    assert "indexed_required_tokens_per_latent" in branch
    assert "indexed_bucket_padding_tokens_per_latent" in branch
    assert "post-stage token 减少 ↑" in branch
    assert "fallback reason" in branch
    assert 'journeyLatencyEvidence("P", resolution)' not in branch
    assert 'transitionV2LatencyEvidence("P", resolution)' not in branch


def test_o_secondary_metrics_keep_ttff_transition_and_roi_scopes_separate():
    secondary = _function_source("variantSecondaryMetrics", "renderSecondaryMetrics")
    assert 'if (variant === "O")' in secondary
    assert "相对 N（独立 transition 同批）" in secondary
    assert "stage 1+ Q/K/V/FFN token 减少 ↑" in secondary
    assert "stage 0 保持全图；首帧发布后才迁移到紧凑人物 ROI" in secondary
    assert "首帧后 cache 迁移 p95 ↓" in secondary
    assert "不计入视觉 TTFF" in secondary
    assert "相对上传背景的远背景漂移 p95 ↓" in secondary
    assert "static_background_drift?.p95" in secondary
    assert "与自动质量门槛同为高置信静态背景 p95" in secondary
    start = secondary.index('if (variant === "O")')
    end = secondary.index("return [metricRow", start)
    branch = secondary[start:end]
    assert "const driftP95" in branch
    assert "static_background_drift?.p95" in branch
    assert "Number.isFinite(driftP95)" in branch
    assert "${driftP95.toFixed(4)} nMAE" in branch


def test_p_secondary_metrics_keep_stage0_post_stage_and_fallback_reason_explicit():
    secondary = _function_source("variantSecondaryMetrics", "renderSecondaryMetrics")
    assert 'if (variant === "P")' in secondary
    start = secondary.index('if (variant === "P")')
    end = secondary.index('return [metricRow("专项指标"', start)
    branch = secondary[start:end]
    assert 'const transitionV2O = transitionV2LatencyEvidence("O", resolution)' in branch
    assert 'comparisonMetricRow(' in branch
    assert "相对 O（transition-v2 同批）" in branch
    assert "stage 0 全图不变" in branch
    assert "post-stage token 减少 ↑" in branch
    assert "fallback reason" in branch
    assert "stage0_tokens_per_latent" in branch
    assert "post_stage0_tokens_per_latent" in branch
    assert "post_stage0_token_reduction_ppm" in branch
    assert "roi_selector_fallback_count" in branch
    assert "roi_selection?.fallback_reason" in branch
    assert "full_frame_mask_fallback" in branch
    assert "mask_profile_diagnostics?.reason" in branch
    assert "与 O/followup 分开计量" in branch
    assert 'transitionLatencyEvidence("N", resolution)' not in branch
    assert 'journeyLatencyEvidence("N", resolution)' not in branch
    assert 'journeyLatencyEvidence("O", resolution)' not in branch


def test_m_static_background_p95_uses_its_declared_local_value():
    secondary = _function_source("variantSecondaryMetrics", "renderSecondaryMetrics")
    start = secondary.index('if (variant === "M")')
    end = secondary.index('if (variant === "N")', start)
    branch = secondary[start:end]
    assert "const driftP95" in branch
    assert "Number.isFinite(driftP95)" in branch
    assert "${driftP95.toFixed(4)} nMAE" in branch
    assert "Number.isFinite(drift)" not in branch


def test_strict_comparator_fails_closed_across_resolution_or_input_identity():
    identity = _function_source("comparisonIdentity", "strictInputMatch")
    strict = _function_source("strictInputMatch", "strictSpeedComparison")
    for field in (
        "resolution",
        "sampleId",
        "avatarId",
        "avatarImageSha256",
        "audioSha256",
        "seed",
        "prompt",
        "maskRevision",
        "maskModelRevision",
        "gitRevision",
        "modelRevision",
        "firstFrameAudioMode",
        "browserAudioMode",
        "kvActiveRange",
    ):
        assert field in identity
        assert f'["{field}",' in strict
    assert "leftIdentity.gitDirty !== false" in strict
    assert "rightIdentity.gitDirty !== false" in strict
    assert "Git 工作树非 clean，禁止计算加速" in strict
    assert "缺少 git_dirty=false provenance，禁止计算加速" in strict
    assert "缺少 ${label} 身份，禁止计算" in strict
    assert "${label} 不一致，禁止跨样例计算" in strict


def test_matrix_visual_cohort_groups_same_input_without_claiming_cross_git_speed():
    strict = _function_source("strictInputMatch", "comparisonCohortKey")
    cohort = SCRIPT[SCRIPT.index("const MATRIX_COHORT_FIELDS"):SCRIPT.index("function comparisonCohortKey")]
    key = _function_source("comparisonCohortKey", "matrixCohortLabel")
    label = _function_source("matrixCohortLabel", "matrixRepresentativeScore")
    filters = _function_source("updateMatrixFilters", "matrixLatencyEvidence")
    latency = _function_source("matrixLatencyEvidence", "bindMatrixToggle")
    for field in (
        "avatarImageSha256",
        "audioSha256",
        "seed",
        "prompt",
        "maskRevision",
        "maskModelRevision",
        "modelRevision",
        "firstFrameAudioMode",
    ):
        assert f'"{field}"' in cohort
    for excluded in ("sampleId", "avatarId", "gitRevision", "browserAudioMode", "kvActiveRange", "reportCohort"):
        assert f'"{excluded}"' not in cohort
    # M/N mask profile is the treatment, while the original mask revision/model
    # remains part of the fair input identity.
    assert '["maskProfile",' not in strict
    assert '"maskProfile"' not in cohort
    assert "identity.gitDirty !== false" in key
    assert "MATRIX_COHORT_FIELDS.some" in key
    assert "不跨批次算加速" in label
    assert "comparisonCohortKey(item)" in filters
    assert "comparisonCohortKey(candidate) === state.matrix.cohortKey" in latency
    assert "candidate.formalBrowserBenchmark === true" in latency


def test_matrix_combines_report_files_for_same_visual_input_and_labels_git_scope():
    identity = _function_source("comparisonIdentity", "strictInputMatch")
    cohort = SCRIPT[SCRIPT.index("const MATRIX_COHORT_FIELDS"):SCRIPT.index("function comparisonCohortKey")]
    filters = _function_source("updateMatrixFilters", "matrixLatencyEvidence")
    render = _function_source("renderMatrix", "createMatrixCard")
    assert "reportCohort: galleryReportCohort(item)" in identity
    assert 'return "transition"' in identity
    assert 'return "transition-v2"' in identity
    assert 'return "transition-v3"' in identity
    assert 'return "followup"' in identity
    assert 'return "roi-diagnostic"' in identity
    assert 'return "canonical"' in identity
    assert '"reportCohort"' not in cohort
    assert "right.variantCount - left.variantCount" in filters
    assert "selectMatrixRepresentatives(entry.items)" in filters
    assert "const gitCount = new Set" in filters
    assert "const playable = selectMatrixRepresentatives(candidates)" in render
    assert "禁止跨批次计算相对加速" in render


def test_matrix_representative_deduplicates_variant_and_prefers_formal_latency():
    score = _function_source("matrixRepresentativeScore", "selectMatrixRepresentatives")
    choose = _function_source("selectMatrixRepresentatives", "setStatusBadge")
    assert "item.formalBrowserBenchmark && Number.isFinite(item.ttff)" in score
    assert 'representatives.get(item.variant)' in choose
    assert 'representatives.set(item.variant, item)' in choose
    assert "matrixRepresentativeScore(item) - matrixRepresentativeScore(current)" in choose


def test_journey_latency_and_automatic_quality_badges_remain_independent():
    update = _function_source("updateVariantCards", "updateJourneyCohortStatus")
    assert "const latencyItem = journeyLatencyEvidence" in update
    assert "const qualityItem = journeyQualityEvidence" in update
    assert "latencyItem?.latencyStatus" in update
    assert "qualityItem?.qualityStatus" in update
    assert "qualityLabel(qualityItem)" in update


def test_relative_rows_use_strict_p95_comparison_and_describe_direction():
    comparison = _function_source("strictSpeedComparison", "metricRow")
    row = _function_source("comparisonMetricRow", "directionalSpeedText")
    secondary = _function_source("variantSecondaryMetrics", "renderSecondaryMetrics")
    assert "strictInputMatch(candidate, baseline)" in comparison
    assert "baseline.ttff / candidate.ttff" in comparison
    assert "TTFF 减少" in row
    assert "TTFF 增加" in row
    assert "${comparison.speedRatio.toFixed(2)} 倍" in row
    assert '["B", "C", "D", "E"]' in secondary
    assert '相对 A（同素材、同分辨率）' in secondary


def test_f_precompute_and_online_ttff_are_separate_named_rows():
    secondary = _function_source("variantSecondaryMetrics", "renderSecondaryMetrics")
    assert "点击前一次性预计算准备" in secondary
    assert "不计入浏览器 TTFF" in secondary
    assert "precompute_prepare_ms" in secondary
    assert "准备一次 / 在线" not in HTML


def test_g_never_mislabels_a_relative_difference_as_static_background_drift():
    secondary = _function_source("variantSecondaryMetrics", "renderSecondaryMetrics")
    assert "相对上传背景的远背景漂移 ↓" in secondary
    assert "相对 A 的 ROI 外差异 ↓" in secondary
    assert "static_background_drift" in secondary
    assert "${drift.toFixed(4)} nMAE" in secondary
    assert "并不等价于相对上传背景的漂移" in secondary
    assert ">0.0595<" not in HTML


def test_h_labels_small_roi_savings_and_calls_sub_one_ratio_slower():
    directional = _function_source("directionalSpeedText", "tokenReductionPercent")
    secondary = _function_source("variantSecondaryMetrics", "renderSecondaryMetrics")
    assert "comparison.speedRatio >= 1" in directional
    assert "快约" in directional
    assert "1 / comparison.speedRatio" in directional
    assert "慢约" in directional
    assert "小 ROI KV/token 减少 ↑" in secondary
    assert "canonical 全图 bucket 节省" in secondary
    assert "相对 F 端到端速度 ↑" in secondary
    assert "小 ROI：KV 节省 / TTFF 倍率" not in HTML


def test_i_uses_strict_f_comparison_and_never_borrows_missing_token_data():
    secondary = _function_source("variantSecondaryMetrics", "renderSecondaryMetrics")
    assert 'if (variant === "I")' in secondary
    assert 'comparisonMetricRow("相对 F（严格同条件）", comparison)' in secondary
    assert "同批 ROI/token 减少 ↑" in secondary
    assert "未跨样例拼数" in secondary


def test_metric_legend_defines_units_direction_and_p95_scope():
    for text in (
        "<strong>ms</strong> = 毫秒",
        "<strong>倍</strong> = 相对速度比例",
        "<strong>%</strong> = 减少 / 增加比例",
        "<strong>nMAE</strong> = 归一化画面误差",
        "<strong>↓</strong> 越低越好",
        "<strong>↑</strong> 越高越好",
        "<strong>p95</strong> = 20 次测量的第 95 百分位，是统计口径，不是单位",
    ):
        assert text in HTML


def test_matrix_ttff_is_formal_same_cohort_and_quality_scope_is_independent():
    card = _function_source("createMatrixCard", "createOverlayImage")
    assert "latencyUsesAnotherSample" not in card
    assert 'ttff.textContent = "TTFF p95 "' in card
    assert "同一 clean cohort 的正式 click→Canvas 浏览器 2+20 基准" in card
    assert "qualityLabel(item, { compact: true })" in card


def test_formal_demo_static_assets_are_cache_busted():
    assert "filename='experiment.css', v='20260901-matrix-cohort-v3'" in HTML
    assert "filename='experiment.js', v='20260901-matrix-cohort-v3'" in HTML
