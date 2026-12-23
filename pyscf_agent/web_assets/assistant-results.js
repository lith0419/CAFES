function renderStatus(status) {
  const value = status || 'unknown';
  const labels = {
    unknown: t('statusNotRun'),
    prepared: t('statusPrepared'),
    needs_input: t('statusNeedsInput'),
    needs_review: t('statusNeedsReview'),
    changed: t('statusChanged'),
    calculating: t('statusCalculating'),
    queued: t('statusQueued'),
    running: t('statusRunning'),
    completed: t('statusCompleted'),
    failed: t('statusFailed'),
    cancelled: t('statusCancelled'),
  };
  const displayValue = labels[value] || value;
  const pill = document.getElementById('status-pill');
  pill.className = `status-pill ${value}`;
  pill.textContent = displayValue;
  document.getElementById('stat-status').textContent = displayValue;
}

function renderStats(payload) {
  document.getElementById('stat-retry').textContent = `${payload.retry_count || 0} / ${payload.max_retries || 0}`;
  document.getElementById('stat-attempts').textContent = String((payload.attempts || []).length);
}

function renderStructuredResults(results) {
  if (!results) {
    setPre('structured-results', '');
    return;
  }
  const compactResults = JSON.parse(JSON.stringify(results));
  delete compactResults.raw_stdout;
  delete compactResults.raw_scf_output;
  delete compactResults.analysis_text;
  if (compactResults.correlation_diagnostics && typeof compactResults.correlation_diagnostics === 'object') {
    delete compactResults.correlation_diagnostics.physics_score;
    delete compactResults.correlation_diagnostics.solver_stress_score;
    const risk = compactResults.correlation_diagnostics.molecular_correlation_risk;
    if (risk && typeof risk === 'object') {
      delete risk.physics_score;
      delete risk.solver_stress_score;
    }
  }
  setPre('structured-results', JSON.stringify(compactResults, null, 2));
}

function formatDiagnosticValue(value) {
  if (value === null || typeof value === 'undefined') {
    return '';
  }
  if (typeof value === 'number') {
    return Number.isFinite(value) ? String(Number(value.toFixed(6))) : String(value);
  }
  if (typeof value === 'object') {
    return JSON.stringify(value);
  }
  return String(value);
}

function prettifyDiagnosticKey(key) {
  const labelMap = {
    gap: 'Gap',
    gap_over_t: 'Gap / |t|',
    homo: 'HOMO',
    lumo: 'LUMO',
    min_spin_channel_gap: 'Min spin-channel gap',
    max_fractionality: 'Max fractionality',
    average_fractionality: 'Average fractionality',
    fractional_orbital_count: 'Fractional orbital count',
    reference_converged: 'Reference converged',
    reference_initial_guess: 'Reference initial guess',
    occupations: 'Natural occupations',
    frontier_occupations: 'Frontier occupations',
    max_abs_t2: 'Max |T2|',
    rms_t2: 'RMS |T2|',
    large_amplitude_count_0_10: '|T2| >= 0.10 count',
    large_amplitude_count_0_20: '|T2| >= 0.20 count',
    mean_double_occupancy: 'Mean double occupancy',
    reference_uncorrelated_estimate: 'Uncorrelated estimate',
    suppression: 'Suppression',
    mean: 'Mean',
    minimum: 'Minimum',
    maximum: 'Maximum',
    mean_abs: 'Mean absolute value',
  };
  if (Object.prototype.hasOwnProperty.call(labelMap, key)) {
    return labelMap[key];
  }
  return String(key || '')
    .replace(/_/g, ' ')
    .replace(/t/g, '|t|')
    .replace(/u/g, 'U')
    .replace(/v/g, 'V');
}

function appendDiagnosticRows(rows, label, value) {
  if (value && typeof value === 'object' && !Array.isArray(value)) {
    const entries = Object.entries(value).filter(([, entryValue]) => entryValue !== null && typeof entryValue !== 'undefined');
    if (!entries.length) {
      rows.push([label, 'n/a']);
      return;
    }
    entries.forEach(([key, entryValue]) => {
      rows.push([`${label}: ${prettifyDiagnosticKey(key)}`, formatDiagnosticValue(entryValue) || 'n/a']);
    });
    return;
  }
  rows.push([label, formatDiagnosticValue(value) || 'n/a']);
}

function hasDiagnosticValue(item) {
  if (!item || item.value === null || typeof item.value === 'undefined') {
    return false;
  }
  if (typeof item.value === 'object' && !Array.isArray(item.value)) {
    return Object.values(item.value).some((value) => value !== null && typeof value !== 'undefined');
  }
  return true;
}

function shouldShowDiagnosticTableRow(item) {
  const hiddenWhenUnavailable = new Set(['mean_field_homo_lumo_gap', 'frontier_orbital_degeneracy', 'max_double_excitation_amplitude']);
  return !(hiddenWhenUnavailable.has(item && item.name) && !hasDiagnosticValue(item));
}

function shouldShowDiagnosticAnalysisNote(item) {
  const hiddenAnalysisItems = new Set(['reference_correlation_energy', 'solver_convergence']);
  if (!item || hiddenAnalysisItems.has(item.name)) {
    return false;
  }
  return shouldShowDiagnosticTableRow(item);
}

function sanitizeDiagnosticSummary(text) {
  if (typeof text !== 'string') {
    return '';
  }
  return text
    .replace(/\s*\(score=[^)]*\)\.?/i, '.')
    .replace(/\s*,\s*score=[^,)]+/i, '')
    .replace(/\s{2,}/g, ' ')
    .trim();
}

function renderStrongCorrelationDiagnostics(results) {
  const panel = document.getElementById('strong-correlation-diagnostics-panel');
  const dataAnalysisNotes = [];
  const levelNotes = [];
  const methodNotes = [];
  const diagnostics = results && results.strong_correlation_diagnostics;
  if (!diagnostics) {
    panel.classList.add('hidden');
    renderTableWithNotes('strong-correlation-diagnostics', [], [], [], t('strongCorrelationDiagnosticsEmpty'), 'diagnostic-table');
    return;
  }
  panel.classList.remove('hidden');
  const parameterSummary = diagnostics.parameter_summary || {};
  const recommendation = diagnostics.method_recommendation || {};
  const labelMap = {
    u_over_t: 'U/t',
    mean_field_homo_lumo_gap: 'Mean-field HOMO-LUMO gap',
    frontier_orbital_degeneracy: 'Frontier orbital degeneracy',
    natural_orbital_occupations: 'Natural occupations',
    max_double_excitation_amplitude: 'Max double-excitation amplitude',
    solver_convergence: 'Solver convergence',
    many_body_gap: 'Many-body gap',
    double_occupancy_suppression: 'Double occupancy',
    nearest_neighbor_spin_correlation: 'Spin correlation',
    nearest_neighbor_charge_correlation: 'Charge correlation',
  };
  const rows = [];
  if (parameterSummary.u_over_t !== null && typeof parameterSummary.u_over_t !== 'undefined') {
    rows.push(['U/t', Number(parameterSummary.u_over_t).toFixed(3)]);
  }
  if (parameterSummary.filling !== null && typeof parameterSummary.filling !== 'undefined') {
    rows.push(['Filling', Number(parameterSummary.filling).toFixed(3)]);
  }
  if (parameterSummary.mean_abs_t !== null && typeof parameterSummary.mean_abs_t !== 'undefined') {
    rows.push(['Mean |t|', Number(parameterSummary.mean_abs_t).toFixed(3)]);
  }
  if (parameterSummary.mean_abs_u !== null && typeof parameterSummary.mean_abs_u !== 'undefined') {
    rows.push(['Mean |U|', Number(parameterSummary.mean_abs_u).toFixed(3)]);
  }
  if (parameterSummary.mean_abs_v !== null && typeof parameterSummary.mean_abs_v !== 'undefined') {
    rows.push(['Mean |V|', Number(parameterSummary.mean_abs_v).toFixed(3)]);
  }
  (diagnostics.diagnostics || []).forEach((item) => {
    if (item.name === 'u_over_t') {
      return;
    }
    if (!shouldShowDiagnosticTableRow(item)) {
      return;
    }
    const label = labelMap[item.name] || item.name || 'diagnostic';
    const categoryLabel = {
      physics: 'Correlation evidence',
      solver_stress: 'Solver reliability',
      context: 'State and parameter context',
    }[item.category];
    appendDiagnosticRows(rows, categoryLabel ? `${categoryLabel} · ${label}` : label, item.value);
  });
  if (diagnostics.summary) {
    const summaryText = sanitizeDiagnosticSummary(diagnostics.summary);
    if (summaryText) {
      levelNotes.push(summaryText);
    }
  }
  levelNotes.push(`Correlation evidence: ${diagnostics.physics_level || 'unknown'} | Solver stress: ${diagnostics.solver_stress_level || 'unknown'}`);
  levelNotes.push(`Overall warning: ${diagnostics.level || 'unknown'} | confidence: ${diagnostics.confidence || 'n/a'}`);
  if (recommendation.preferred && recommendation.preferred.length) {
    methodNotes.push(`Preferred methods: ${recommendation.preferred.join(', ')}`);
  }
  if (recommendation.usable_for_trends && recommendation.usable_for_trends.length) {
    methodNotes.push(`Trend methods: ${recommendation.usable_for_trends.join(', ')}`);
  }
  if (recommendation.risky && recommendation.risky.length) {
    methodNotes.push(`Risky methods: ${recommendation.risky.join(', ')}`);
  }
  if (Array.isArray(diagnostics.limitations)) {
    diagnostics.limitations.forEach((item) => {
      if (typeof item === 'string' && item.trim()) {
        levelNotes.push(item);
      }
    });
  }
  if (Array.isArray(diagnostics.diagnostics)) {
    diagnostics.diagnostics.forEach((item) => {
      if (shouldShowDiagnosticAnalysisNote(item) && typeof item.interpretation === 'string' && item.interpretation.trim()) {
        const label = labelMap[item.name] || item.name || 'diagnostic';
        dataAnalysisNotes.push(`${label}: ${item.interpretation}`);
      }
    });
  }
  renderTableWithSections('strong-correlation-diagnostics', ['Item', 'Value'], rows, [
    { title: t('diagnosticDataAnalysisTitle'), items: dataAnalysisNotes },
    { title: t('diagnosticLevelTitle'), items: levelNotes },
    { title: t('diagnosticMethodTitle'), items: methodNotes },
  ], t('strongCorrelationDiagnosticsEmpty'), 'diagnostic-table');
}

function renderActiveSpaceAudit(results) {
  const panel = document.getElementById('active-space-audit-panel');
  const activeSpace = results && results.active_space;
  const audit = activeSpace && activeSpace.audit;
  if (!audit) {
    panel.classList.add('hidden');
    renderTableWithNotes('active-space-audit', [], [], [], t('activeSpaceAuditEmpty'), 'compact');
    return;
  }
  panel.classList.remove('hidden');
  const consistency = audit.ncas_nelecas_consistency || {};
  const approval = audit.manual_approval || {};
  const recommendation = audit.method_recommendation || {};
  const decision = audit.candidate_decision || {};
  const candidates = Array.isArray(audit.candidate_active_spaces) ? audit.candidate_active_spaces : [];
  const selectedCandidate = candidates.find((item) => item && item.recommended)
    || candidates.find((item) => item && item.method === audit.selected_candidate_method)
    || {};
  const expansionCandidate = candidates.find(
    (item) => item && item.method === decision.expansion_candidate_method,
  ) || {};
  const candidateEvaluation = selectedCandidate.evaluation || {};
  const evidenceCoverage = candidateEvaluation.evidence_coverage || {};
  const notes = [];
  if (Array.isArray(consistency.messages)) {
    consistency.messages.forEach((item) => {
      if (typeof item === 'string' && item.trim()) {
        notes.push(item);
      }
    });
  }
  if (recommendation.recommended_next_step) {
    notes.push(`Next step: ${recommendation.recommended_next_step}`);
  }
  if (decision.reason) {
    notes.push(decision.reason);
  }
  if (decision.expansion_reason) {
    notes.push(decision.expansion_reason);
  }
  const alternatives = sortedActiveSpaceCandidates(candidates)
    .filter((item) => item
      && item.method !== selectedCandidate.method
      && item.method !== expansionCandidate.method
      && ['available', 'mapping_ambiguous'].includes(item.status))
    .map(activeSpaceCandidateLabel);
  if (alternatives.length) {
    notes.push(`Alternatives retained in ActiveSpaceAudit: ${alternatives.join('; ')}`);
  }
  const rows = [
    ['CAS', `(${consistency.final_nelecas ?? activeSpace.nelecas ?? 'n/a'}, ${consistency.final_ncas ?? activeSpace.ncas ?? 'n/a'})`],
    ['Orbital index basis', audit.orbital_index_basis || 'canonical_mo'],
    ['Selection method', audit.selection_method || activeSpace.selection_method || 'n/a'],
    ['Recommended candidate', selectedCandidate.method || audit.selected_candidate_method || 'n/a'],
    ['Next expansion candidate', expansionCandidate.method ? activeSpaceCandidateLabel(expansionCandidate) : null],
    ['Candidate role', selectedCandidate.role || 'n/a'],
    ['Evidence coverage', Number.isFinite(Number(evidenceCoverage.coverage)) ? `${(Number(evidenceCoverage.coverage) * 100).toFixed(1)}%` : 'n/a'],
    ['Selection confidence', decision.confidence || 'n/a'],
    ['Approval', approval.status || (activeSpace.approved ? 'approved' : 'requires_user_review')],
    ['Consistency', consistency.consistent ? 'passed' : 'needs review'],
  ];
  (audit.selected_orbitals || []).forEach((orbital) => {
    const natural = Array.isArray(orbital.natural_orbital_occupations)
      ? orbital.natural_orbital_occupations
          .filter((item) => item && item.occupation !== null && typeof item.occupation !== 'undefined')
          .map((item) => `NO ${item.natural_orbital_index}:${Number(item.occupation).toFixed(4)}`)
          .join(', ')
      : '';
    const reason = Array.isArray(orbital.selection_reasons) ? orbital.selection_reasons.join('; ') : '';
    const parts = [
      orbital.energy !== null && typeof orbital.energy !== 'undefined' ? `e=${Number(orbital.energy).toFixed(6)}` : '',
      orbital.occupation !== null && typeof orbital.occupation !== 'undefined' ? `occ=${Number(orbital.occupation).toFixed(4)}` : '',
      natural ? `NOON=${natural}` : '',
      orbital.t2_importance !== null && typeof orbital.t2_importance !== 'undefined' ? `max|t2|=${Number(orbital.t2_importance).toFixed(4)}` : '',
      reason,
    ].filter(Boolean);
    rows.push([`Orbital ${orbital.index}`, parts.join(' | ')]);
  });
  renderTableWithNotes('active-space-audit', ['Item', 'Value'], rows, notes, t('activeSpaceAuditEmpty'), 'compact');
}

function block2DmrgResult(results) {
  if (!results || typeof results !== 'object') {
    return null;
  }
  if (results.dmrg_result && typeof results.dmrg_result === 'object') {
    return results.dmrg_result;
  }
  const casResult = results.cas_result;
  return casResult && casResult.dmrg_result && typeof casResult.dmrg_result === 'object'
    ? casResult.dmrg_result
    : null;
}

function compactOrbitalPermutation(values) {
  if (!Array.isArray(values) || !values.length) {
    return '';
  }
  const displayed = values.slice(0, 16).join(', ');
  return values.length > 16 ? `${displayed}, ... (${values.length})` : displayed;
}

function isIdentityPermutation(values) {
  return Array.isArray(values) && values.length > 0 && values.every((value, index) => Number(value) === index);
}

function block2OrbitalBasisLabel(value) {
  const labels = {
    canonical: 'Canonical orbitals',
    casscf_optimized_active_space: 'CASSCF-optimized active orbitals',
    localized_active_space: 'Localized active orbitals',
  };
  return labels[value] || String(value || '').replace(/_/g, ' ');
}

function block2AvailabilityLabel(value) {
  const labels = {
    available: 'available from block2 NPDM',
    available_fallback: 'available from spin-free 1/2-RDM fallback',
    unavailable: 'unavailable',
    not_computed_order_limit: 'not computed (requires NPDM above the 2-RDM limit)',
  };
  return labels[value] || value;
}

function formatBlock2Energy(value) {
  const numeric = Number(value);
  if (!Number.isFinite(numeric)) {
    return 'n/a';
  }
  if (numeric !== 0 && Math.abs(numeric) < 1e-5) {
    return numeric.toExponential(3);
  }
  return numeric.toFixed(6);
}

function setBlock2SectionVisibility(sectionId, visible) {
  const section = document.getElementById(sectionId);
  section.classList.toggle('hidden', !visible);
}

function renderBlock2Empty(element, message) {
  const empty = document.createElement('p');
  empty.className = 'block2-empty';
  empty.textContent = message;
  element.appendChild(empty);
}

function renderBlock2Bars(elementId, values, labelPrefix, emptyMessage = 'Not requested') {
  const element = document.getElementById(elementId);
  element.innerHTML = '';
  if (!Array.isArray(values) || !values.length) {
    renderBlock2Empty(element, emptyMessage);
    return;
  }
  const finiteValues = values.map((value) => Number(value)).filter((value) => Number.isFinite(value));
  const maximum = Math.max(...finiteValues.map((value) => Math.abs(value)), Number.EPSILON);
  values.forEach((rawValue, index) => {
    const value = Number(rawValue);
    if (!Number.isFinite(value)) {
      return;
    }
    const row = document.createElement('div');
    row.className = 'block2-bar-row';
    const label = document.createElement('span');
    label.textContent = `${labelPrefix}${index}`;
    const track = document.createElement('span');
    track.className = 'block2-bar-track';
    const fill = document.createElement('span');
    fill.className = 'block2-bar-fill';
    fill.style.width = `${Math.max(1, Math.min(100, 100 * Math.abs(value) / maximum))}%`;
    track.appendChild(fill);
    const formatted = document.createElement('span');
    formatted.textContent = Number(value.toPrecision(4)).toString();
    row.append(label, track, formatted);
    element.appendChild(row);
  });
}

function renderBlock2MutualInformation(entanglement) {
  const element = document.getElementById('block2-mutual-information');
  element.innerHTML = '';
  const matrix = entanglement.orbital_mutual_information;
  if (!Array.isArray(matrix) || !matrix.length || !matrix.every((row) => Array.isArray(row))) {
    if (entanglement.orbital_mutual_information_artifact) {
      renderBlock2Empty(element, 'Stored in the block2 array artifact');
    } else if ((entanglement.availability || {}).mutual_information === 'not_computed_order_limit') {
      renderBlock2Empty(element, 'Not computed because orbital mutual information requires NPDM terms above the 2-RDM limit');
    } else if ((entanglement.availability || {}).mutual_information === 'unavailable') {
      renderBlock2Empty(element, 'Unavailable because the block2 NPDM interface failed; see Structured Results for details');
    } else {
      renderBlock2Empty(element, 'Not requested');
    }
    return;
  }
  const values = matrix.flat().map((value) => Number(value)).filter((value) => Number.isFinite(value));
  const maximum = Math.max(...values.map((value) => Math.abs(value)), Number.EPSILON);
  element.style.gridTemplateColumns = `repeat(${matrix[0].length}, minmax(0, 1fr))`;
  matrix.forEach((row, rowIndex) => {
    row.forEach((rawValue, columnIndex) => {
      const value = Number(rawValue);
      const fraction = Number.isFinite(value) ? Math.min(1, Math.abs(value) / maximum) : 0;
      const cell = document.createElement('span');
      cell.className = 'block2-matrix-cell';
      cell.style.background = `rgb(${Math.round(241 - 226 * fraction)}, ${Math.round(245 - 127 * fraction)}, ${Math.round(249 - 139 * fraction)})`;
      cell.title = `I(${rowIndex}, ${columnIndex}) = ${Number.isFinite(value) ? Number(value.toPrecision(5)) : 'n/a'}`;
      element.appendChild(cell);
    });
  });
}

function renderBlock2Analysis(results) {
  const panel = document.getElementById('block2-analysis-panel');
  const dmrg = block2DmrgResult(results);
  if (!dmrg) {
    panel.classList.add('hidden');
    return;
  }
  panel.classList.remove('hidden');
  const convergence = dmrg.convergence || {};
  const symmetry = dmrg.symmetry_analysis || {};
  const restart = dmrg.restart || {};
  const entanglement = dmrg.entanglement_diagnostics || {};
  const adaptiveSchedule = dmrg.adaptive_schedule || {};
  const bondPlan = dmrg.bond_dimension_plan || {};
  const errorEstimate = dmrg.energy_error_estimate || {};
  const runtimeResources = dmrg.threading || {};
  const casResult = results && results.cas_result && typeof results.cas_result === 'object'
    ? results.cas_result
    : {};
  const provenance = casResult.orbital_provenance && typeof casResult.orbital_provenance === 'object'
    ? casResult.orbital_provenance
    : {};
  const ordering = dmrg.orbital_ordering && typeof dmrg.orbital_ordering === 'object'
    ? dmrg.orbital_ordering
    : {};
  const casscf = dmrg.casscf && typeof dmrg.casscf === 'object'
    ? dmrg.casscf
    : {};
  const entanglementConfiguration = dmrg.configuration || {};
  const entanglementAvailability = entanglement.availability || {};
  const localizationApplied = provenance.localization_applied === true;
  const permutation = ordering.permutation;
  const requestedRoots = Number(
    casscf.nroots
    || dmrg.requested_root_count
    || entanglementConfiguration.nroots
    || (Array.isArray(dmrg.state_energies) ? dmrg.state_energies.length : 1),
  );
  const isStateAveraged = requestedRoots > 1;
  const rows = [
    ['Converged', dmrg.converged ? 'yes' : 'no'],
    ['Orbital optimization', casscf.orbital_converged === true
      ? 'converged'
      : (casscf.orbital_converged === false ? 'not converged' : null)],
    ['CASSCF macro iterations', casscf.macro_iterations],
    ['DMRG solver calls', casscf.active_space_solver_calls],
    ['State optimization', casscf.orbital_optimization_mode],
    ['Number of roots', casscf.nroots],
    ['State-average weights', isStateAveraged && Array.isArray(dmrg.state_average_weights) ? dmrg.state_average_weights.join(', ') : null],
    ['State-average energy', isStateAveraged ? dmrg.state_average_energy : null],
    ['Reported diagnostics', dmrg.reported_diagnostics_scope === 'ground_state'
      ? 'Ground state (root 0)'
      : dmrg.reported_diagnostics_scope],
    ['Execution threads', runtimeResources.effective_n_threads],
    ['block2 stack memory', Number.isFinite(Number(runtimeResources.effective_stack_memory_bytes))
      ? `${Number((Number(runtimeResources.effective_stack_memory_bytes) / (1024 ** 3)).toPrecision(4))} GiB (${runtimeResources.stack_memory_source || 'default'})`
      : null],
    ['Sweeps', convergence.sweeps_completed],
    ['Final discarded weight', convergence.final_discarded_weight],
    ['Final energy change', convergence.final_energy_change],
    ['Adaptive stages', adaptiveSchedule.adaptive_stages_used],
    ['Final bond dimension', adaptiveSchedule.final_bond_dimension],
    ['Requested bond dimensions', Array.isArray(bondPlan.requested_bond_dimensions) ? bondPlan.requested_bond_dimensions.join(', ') : null],
    ['Planned bond-dimension cap', bondPlan.exact_bond_dimension_cap],
    ['Effective bond dimensions', Array.isArray(bondPlan.effective_bond_dimensions) ? bondPlan.effective_bond_dimensions.join(', ') : null],
    ['Bond-dimension cap applied', bondPlan.cap_applied === true
      ? 'yes'
      : (bondPlan.cap_applied === false ? 'no' : null)],
    ['Adaptive budget', adaptiveSchedule.budget_exhausted === true
      ? 'exhausted'
      : (adaptiveSchedule.budget_exhausted === false ? 'available' : null)],
    ['Estimated energy error', errorEstimate.estimated_absolute_error],
    ['Error estimate method', errorEstimate.method],
    ['Extrapolated energy', errorEstimate.extrapolated_energy],
    ['Symmetry', symmetry.symmetry_backend],
    ['<S^2>', symmetry.spin_square],
    ['Inferred total spin', symmetry.inferred_total_spin],
    ['Entanglement source', entanglement.backend === 'spin_free_rdm_fallback'
      ? 'spin-free 1/2-RDM fallback'
      : (entanglement.backend === 'block2_npdm_sz_from_su2'
        ? 'block2 NPDM (SU2 wavefunction analyzed in fixed-Sz form)'
        : (entanglement.backend === 'block2_npdm' ? 'block2 NPDM' : null))],
    ['Single-orbital entropy', block2AvailabilityLabel(entanglementAvailability.single_orbital_entropy)],
    ['Orbital mutual information', block2AvailabilityLabel(entanglementAvailability.mutual_information)],
    ['MPS restart', restart.requested ? (restart.applied ? 'applied' : 'not applied') : 'not requested'],
    ['Source case', restart.source_case_id],
    ['Source checkpoint', restart.source_scratch_directory],
    ['Initial active orbitals', provenance.input_basis ? block2OrbitalBasisLabel(provenance.input_basis) : null],
    ['Final active orbitals', provenance.output_basis ? block2OrbitalBasisLabel(provenance.output_basis) : null],
    ['Localization', localizationApplied && provenance.localization_method
      ? `${provenance.localization_method} (${provenance.localization_scope || 'analysis'}; ${provenance.localization_applied ? 'applied' : 'not applied'})`
      : null],
    ['Localized active columns', Array.isArray(provenance.active_column_range) ? provenance.active_column_range.join(' - ') : null],
    ['Orthonormality error', provenance.orthonormality_max_abs_error],
    ['DMRG orbital ordering', ordering.requested_method || provenance.orbital_ordering],
    ['Executed permutation', isIdentityPermutation(permutation) ? null : compactOrbitalPermutation(permutation)],
  ].filter((row) => row[1] !== null && typeof row[1] !== 'undefined');
  renderTableWithNotes(
    'block2-analysis-summary',
    ['Item', 'Value'],
    rows,
    [],
    'No block2 summary is available',
    'compact'
  );
  const stateEnergies = Array.isArray(dmrg.state_energies) ? dmrg.state_energies : [];
  const excitationEnergies = Array.isArray(dmrg.excitation_energies) ? dmrg.excitation_energies : [];
  const showStateEnergies = requestedRoots > 1 || stateEnergies.length > 1;
  setBlock2SectionVisibility('block2-state-section', showStateEnergies);
  if (showStateEnergies) {
    renderTableWithNotes(
      'block2-state-energies',
      ['Root', 'Total energy (a.u.)', 'Excitation energy (a.u.)'],
      stateEnergies.map((energy, index) => [
        index === 0 ? '0 (ground)' : String(index),
        formatBlock2Energy(energy),
        formatBlock2Energy(excitationEnergies[index]),
      ]),
      [],
      'No targeted state energies are available',
      'block2-state-table'
    );
  } else {
    document.getElementById('block2-state-energies').innerHTML = '';
  }
  const entropyValues = entanglement.single_orbital_entropy;
  const bipartiteValues = entanglement.bipartite_entanglement;
  const mutualInformation = entanglement.orbital_mutual_information;
  const hasEntropy = Array.isArray(entropyValues) && entropyValues.length > 0;
  const hasMutualInformation = (
    Array.isArray(mutualInformation) && mutualInformation.length > 0
  ) || Boolean(entanglement.orbital_mutual_information_artifact);
  const hasBipartite = Array.isArray(bipartiteValues) && bipartiteValues.length > 0;
  const entropyRequested = Boolean(entanglementConfiguration.compute_entanglement)
    || Boolean(entanglementConfiguration.compute_mutual_information);
  const mutualInformationRequested = Boolean(entanglementConfiguration.compute_mutual_information);
  const bipartiteRequested = Boolean(entanglementConfiguration.compute_bipartite_entanglement);
  const showEntropy = hasEntropy;
  const showMutualInformation = hasMutualInformation;
  const showBipartite = hasBipartite;
  setBlock2SectionVisibility('block2-entropy-section', showEntropy);
  setBlock2SectionVisibility('block2-mutual-section', showMutualInformation);
  setBlock2SectionVisibility('block2-bipartite-section', showBipartite);
  const entanglementGrid = document.getElementById('block2-entanglement-grid');
  const entanglementNote = document.getElementById('block2-entanglement-note');
  const hasEntanglementSection = showEntropy || showMutualInformation || showBipartite;
  const visibleEntanglementSections = [showEntropy, showMutualInformation, showBipartite]
    .filter(Boolean).length;
  entanglementGrid.classList.toggle('hidden', !hasEntanglementSection);
  entanglementGrid.classList.toggle('single-column', visibleEntanglementSections === 1);
  const unavailableDiagnostics = [];
  if (entropyRequested && !hasEntropy) {
    unavailableDiagnostics.push('single-orbital entropy');
  }
  if (mutualInformationRequested && !hasMutualInformation) {
    unavailableDiagnostics.push('orbital mutual information');
  }
  if (bipartiteRequested && !hasBipartite) {
    unavailableDiagnostics.push('bipartite entanglement');
  }
  const anyEntanglementRequested = entropyRequested
    || mutualInformationRequested
    || bipartiteRequested;
  entanglementNote.textContent = unavailableDiagnostics.length
    ? `Unavailable requested diagnostics: ${unavailableDiagnostics.join(', ')}. See Structured Results for provider details.`
    : (!hasEntanglementSection && !anyEntanglementRequested
      ? 'Entanglement diagnostics were not requested for this run.'
      : '');
  entanglementNote.classList.toggle('hidden', !entanglementNote.textContent);
  const entropyEmptyMessage = entanglementAvailability.single_orbital_entropy === 'unavailable'
    ? 'Unavailable; see Structured Results for the block2 and fallback errors'
    : 'Requested but unavailable; see Structured Results for details';
  const bipartiteEmptyMessage = entanglementConfiguration.compute_bipartite_entanglement
    ? 'Requested but unavailable; see Structured Results for details'
    : '';
  renderBlock2Bars('block2-orbital-entropy', entropyValues, 's', entropyEmptyMessage);
  renderBlock2Bars('block2-bipartite-entanglement', bipartiteValues, 'b', bipartiteEmptyMessage);
  renderBlock2MutualInformation(entanglement);
}

function renderTargetedStateEnergies(results) {
  const panel = document.getElementById('state-energies-panel');
  const element = document.getElementById('state-energies');
  const stateEnergies = results && Array.isArray(results.state_energies)
    ? results.state_energies
    : [];
  const requestedOutputs = results && Array.isArray(results.requested_outputs)
    ? results.requested_outputs
    : [];
  const requestedRootCount = Number(results && results.requested_root_count);
  const shouldShow = !block2DmrgResult(results)
    && stateEnergies.length > 0
    && (requestedRootCount > 1 || requestedOutputs.includes('excited_states'));
  panel.classList.toggle('hidden', !shouldShow);
  if (!shouldShow) {
    element.innerHTML = '';
    return;
  }
  const excitationEnergies = Array.isArray(results.excitation_energies)
    ? results.excitation_energies
    : [];
  const unit = results.energy_unit || 'a.u.';
  const diagnostics = results.correlation_diagnostics || {};
  const manifold = diagnostics.low_energy_manifold || {};
  const notes = [];
  const classificationLabels = {
    numerically_degenerate: 'The computed ground-state manifold is numerically degenerate.',
    near_degenerate: 'The computed low-energy roots are near-degenerate.',
    isolated_within_computed_sector: 'The lowest root is isolated within the computed sector.',
  };
  if (classificationLabels[manifold.classification]) {
    notes.push(classificationLabels[manifold.classification]);
  }
  if (manifold.spectrum_scope) {
    notes.push(`Scope: ${String(manifold.spectrum_scope).replace(/_/g, ' ')}.`);
  }
  if (manifold.manifold_may_extend_beyond_computed_roots) {
    notes.push('The low-energy manifold reaches the requested root limit; increase nroots before concluding its size.');
  }
  renderTableWithNotes(
    'state-energies',
    ['Root', `Total energy (${unit})`, `Excitation energy (${unit})`],
    stateEnergies.map((energy, index) => [
      index === 0 ? '0 (ground)' : String(index),
      Number(energy).toPrecision(10),
      excitationEnergies[index] === null || typeof excitationEnergies[index] === 'undefined'
        ? 'n/a'
        : Number(excitationEnergies[index]).toPrecision(8),
    ]),
    notes,
    'No targeted state energies are available',
    'compact'
  );
}

function activeSpaceAuditContract(activeSpace) {
  const audit = activeSpace && activeSpace.audit;
  const consistency = audit && audit.ncas_nelecas_consistency ? audit.ncas_nelecas_consistency : {};
  const selectedOrbitals = audit && Array.isArray(audit.selected_orbitals) ? audit.selected_orbitals : [];
  const fallbackNcas = selectedOrbitals.length || null;
  return {
    ncas: consistency.final_ncas ?? activeSpace.ncas ?? fallbackNcas,
    nelecas: consistency.final_nelecas ?? activeSpace.nelecas ?? consistency.estimated_nelecas ?? null,
    selection_method: activeSpace.selection_method === 'avas' && activeSpace.initial_mo_coeff ? 'avas' : 'manual',
    orbital_indices: (Array.isArray(activeSpace.orbital_indices) && activeSpace.orbital_indices.length) || isSpinResolvedOrbitalIndices(activeSpace.orbital_indices)
      ? activeSpace.orbital_indices
      : selectedOrbitals.map((item) => item.index).filter((item) => item !== null && typeof item !== 'undefined'),
    avas_targets: Array.isArray(activeSpace.avas_targets) ? activeSpace.avas_targets : [],
    avas_threshold: activeSpace.avas_parameters && activeSpace.avas_parameters.threshold ? activeSpace.avas_parameters.threshold : 0.2,
    initial_mo_coeff: activeSpace.initial_mo_coeff || null,
    target_method: activeSpace.target_method || (audit.method_recommendation && audit.method_recommendation.target_method) || null,
    target_solver: activeSpace.target_solver || (audit.method_recommendation && audit.method_recommendation.target_solver) || null,
    target_solver_options: activeSpace.target_solver_options
      || (audit.method_recommendation && audit.method_recommendation.target_solver_options)
      || {},
  };
}

function writeActiveSpaceContractToForm(contract, approved) {
  document.getElementById('active-space-enabled').checked = true;
  setSelectValue('active-space-method', contract.selection_method || 'manual');
  document.getElementById('ncas').value = contract.ncas !== null && typeof contract.ncas !== 'undefined' ? String(contract.ncas) : '';
  document.getElementById('nelecas').value = Array.isArray(contract.nelecas) ? contract.nelecas.join(',') : (contract.nelecas !== null && typeof contract.nelecas !== 'undefined' ? String(contract.nelecas) : '');
  document.getElementById('active-orbitals').value = activeOrbitalIndicesToText(contract.orbital_indices);
  document.getElementById('avas-targets').value = Array.isArray(contract.avas_targets) ? contract.avas_targets.join(', ') : '';
  document.getElementById('avas-threshold').value = contract.avas_threshold ? String(contract.avas_threshold) : '0.2';
  document.getElementById('active-space-approved').checked = Boolean(approved);
  document.getElementById('active-space-section').open = true;
  syncActiveSpaceMethodControls();
  updateActiveSpaceSummary();
  invalidatePendingExecution();
  snapshotCurrentTaskSession();
}

function renderDefaultsAndRetries(payload) {
  const items = [];
  (payload.applied_defaults || []).forEach((item) => {
    items.push(`${item.field} = ${JSON.stringify(item.value)} (${item.reason})`);
  });
  items.push(`retry_count = ${payload.retry_count || 0} / ${payload.max_retries || 0}`);
  renderList('defaults-and-retries', items, t('defaultsAndRetriesEmpty'));
}

function renderDiagnostics(payload) {
  const items = [];
  (payload.validation_errors || []).forEach((message) => {
    items.push(`Validation error: ${message}`);
  });
  (payload.clarification_questions || []).forEach((question) => {
    items.push(`Needs input: ${question}`);
  });
  (payload.errors || []).forEach((error) => {
    const code = error.code ? `[${error.code}] ` : '';
    const stage = error.stage ? ` (${error.stage})` : '';
    items.push(`Structured error${stage}: ${code}${error.message || ''}`);
  });
  renderList('diagnostics', items, t('diagnosticsEmpty'));
}

function renderAttempts(payload) {
  const items = (payload.attempts || []).map((attempt) => {
    const parts = [
      `#${attempt.index || '?'}`,
      `status=${attempt.status || 'unknown'}`,
      `stage=${attempt.stage || 'unknown'}`,
      `retry=${attempt.retry_count || 0}`,
    ];
    if (attempt.timestamp) {
      parts.push(`time=${attempt.timestamp}`);
    }
    if (attempt.errors && attempt.errors.length) {
      parts.push(`errors=${attempt.errors.map((item) => item.code || item.message || 'unknown').join(', ')}`);
    }
    return parts.join(' | ');
  });
  renderList('attempts', items, t('attemptsEmpty'));
}

function renderRawOutputs(payload) {
  const rawStdout = payload.raw_stdout || '';
  const rawScfOutput = payload.raw_scf_output || '';
  const analysisText = payload.analysis_text || '';
  const rawStdoutIsDuplicate = rawStdout && rawStdout === rawScfOutput && !analysisText;

  setPre('raw-scf-output', rawScfOutput || t('noPyscfOut'));
  setPre('raw-stdout', rawStdoutIsDuplicate ? t('sameAsPyscfOut') : (rawStdout || t('noAgentOut')));
  const blocks = [];
  if (payload.raw_stderr) {
    blocks.push(`[raw_stderr]\n${payload.raw_stderr}`);
  }
  if (analysisText) {
    blocks.push(`[analysis_text]\n${analysisText}`);
  }
  setPre('stderr-and-analysis', blocks.length ? blocks.join('\n\n') : t('noStderrAnalysis'));
}

let resultAnalysisGeneration = 0;
let activeResultAnalysisRequest = null;
let wikiExtractionState = null;

function resultAnalysisContext() {
  return {
    sessionId: typeof activeTaskSessionId === 'undefined' ? '' : activeTaskSessionId,
    report: lastExecutionPayload,
    request: lastExecutedRequestText,
    generation: resultAnalysisGeneration,
  };
}

function resultAnalysisContextIsCurrent(context) {
  const current = resultAnalysisContext();
  return context.sessionId === current.sessionId && context.report === current.report
    && context.request === current.request && context.generation === current.generation;
}

function invalidateResultAnalysis() {
  cacheAnalyzedResultSession();
  resultAnalysisGeneration += 1;
  activeResultAnalysisRequest = null;
  wikiExtractionState = null;
  if (lastExecutionPayload) {
    const { analysis_id, result_analysis, ...report } = lastExecutionPayload;
    lastExecutionPayload = report;
  }
  renderWikiExtractionControls();
}

function renderWikiExtractionControls() {
  const container = document.getElementById('wiki-extraction-controls');
  const button = document.getElementById('extract-wiki-candidates');
  if (!container || !button) return;
  const available = Boolean(lastExecutionPayload && lastExecutionPayload.analysis_id);
  container.classList.toggle('hidden', !available);
  const state = wikiExtractionState && resultAnalysisContextIsCurrent(wikiExtractionState.context)
    ? wikiExtractionState : null;
  button.disabled = !available || Boolean(state && state.pending);
  button.textContent = t(state && state.pending ? 'wikiExtractLoading' : 'wikiExtract');
  const status = document.getElementById('wiki-extraction-status');
  status.textContent = available && state
    ? (state.error || t(state.message || 'wikiExtractLoading').replace('{count}', String((state.candidates || []).length))) : '';
  const links = document.getElementById('wiki-extraction-links');
  links.textContent = '';
  if (!available || !state) return;
  (state.candidates || []).forEach((candidate) => {
    const link = document.createElement('a');
    link.href = AgentUI.appUrl(`/wiki/?candidate=${encodeURIComponent(candidate.candidate_id)}`);
    link.textContent = `${t('wikiReviewCandidate')}: ${candidate.title || candidate.candidate_id}`;
    links.appendChild(link);
  });
}

async function extractWikiCandidates() {
  const context = resultAnalysisContext();
  const analysisId = context.report && context.report.analysis_id;
  if (!analysisId || (wikiExtractionState && wikiExtractionState.pending
      && resultAnalysisContextIsCurrent(wikiExtractionState.context))) return;
  const state = { context, pending: true, candidates: [] };
  wikiExtractionState = state;
  renderWikiExtractionControls();
  try {
    const response = await fetch(AgentUI.appUrl('/api/wiki/extract'), {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ analysis_id: analysisId }),
    });
    const payload = await response.json();
    if (wikiExtractionState !== state || !resultAnalysisContextIsCurrent(context)) return;
    if (!response.ok) throw new Error(payload.error || t('wikiExtractFailed'));
    state.candidates = (Array.isArray(payload.candidates) ? payload.candidates : [])
      .filter((candidate) => candidate && typeof candidate.candidate_id === 'string' && candidate.candidate_id);
    state.message = !state.candidates.length ? 'wikiExtractEmpty'
      : payload.reused ? 'wikiExtractReused' : 'wikiExtractDone';
  } catch (error) {
    if (wikiExtractionState === state && resultAnalysisContextIsCurrent(context)) {
      state.error = `${t('wikiExtractFailed')}: ${error instanceof Error ? error.message : String(error)}`;
    }
  } finally {
    if (wikiExtractionState === state && resultAnalysisContextIsCurrent(context)) {
      state.pending = false;
      renderWikiExtractionControls();
    }
  }
}

function clearPanels(options = {}) {
  document.getElementById('conversation').innerHTML = '';
  document.getElementById('summary').innerHTML = '';
  document.getElementById('input-preview').textContent = '';
  document.getElementById('structured-results').textContent = '';
  document.getElementById('strong-correlation-diagnostics-panel').classList.add('hidden');
  document.getElementById('strong-correlation-diagnostics').innerHTML = '';
  document.getElementById('active-space-audit-panel').classList.add('hidden');
  document.getElementById('active-space-audit').innerHTML = '';
  document.getElementById('state-energies-panel').classList.add('hidden');
  document.getElementById('state-energies').innerHTML = '';
  document.getElementById('block2-analysis-panel').classList.add('hidden');
  document.getElementById('block2-analysis-summary').innerHTML = '';
  document.getElementById('block2-state-energies').innerHTML = '';
  document.getElementById('block2-orbital-entropy').innerHTML = '';
  document.getElementById('block2-mutual-information').innerHTML = '';
  document.getElementById('block2-bipartite-entanglement').innerHTML = '';
  document.getElementById('llm-result-analysis').textContent = llmResultAnalysisAvailable() ? t('llmResultAnalysisEmpty') : t('llmResultAnalysisUnavailable');
  document.getElementById('defaults-and-retries').innerHTML = '';
  document.getElementById('diagnostics').innerHTML = '';
  document.getElementById('attempts').innerHTML = '';
  document.getElementById('raw-stdout').textContent = '';
  document.getElementById('raw-scf-output').textContent = '';
  document.getElementById('stderr-and-analysis').textContent = '';
  if (!options.preserveState) {
    pendingStructuredRequest = {};
    lastExecutionPayload = null;
    lastExecutedRequestText = '';
    clearApprovalPanel();
    clearComputeConfirmPanel();
    resetPrepareCache();
  }
  updateRequestPlaceholder(null);
  renderStatus('unknown');
  renderStats({ retry_count: 0, max_retries: 0, attempts: [] });
  setAnalyzeState(false);
  renderWikiExtractionControls();
}

function setRunState(isRunning) {
  const button = document.getElementById('run');
  button.disabled = isRunning;
  button.textContent = isRunning ? t('runLoading') : t('run');
}

function llmResultAnalysisAvailable() {
  return currentPrepareCacheScope !== 'llm:disabled';
}

function canAnalyzeCurrentResult() {
  return llmResultAnalysisAvailable() && !!lastExecutionPayload && !!lastExecutedRequestText;
}

function setAnalyzeState(isRunning) {
  const button = document.getElementById('analyze-result');
  if (isRunning) {
    button.disabled = true;
    button.textContent = t('analyzeLoading');
    return;
  }
  if (!llmResultAnalysisAvailable()) {
    button.disabled = true;
    button.textContent = t('analyzeUnavailable');
    return;
  }
  button.disabled = !canAnalyzeCurrentResult();
  button.textContent = t('analyzeResult');
}

function dmetFiniteNumber(value) {
  return typeof value === 'number' && Number.isFinite(value) ? value : null;
}

function dmetEvidenceValue(value) {
  if (dmetFiniteNumber(value) !== null && value !== 0 && Math.abs(value) < 0.001) return value.toExponential(3);
  return formatDiagnosticValue(value);
}

function dmetEvidenceStatus(values) {
  if (values.some((value) => value === false)) return 'Not converged';
  if (!values.length || values.every((value) => value !== true)) return 'Not recorded';
  return values.every((value) => value === true)
    ? 'Converged' : 'Incomplete evidence';
}

function normalizeDmetSolverEvidence(dmet) {
  const details = Array.isArray(dmet.impurity_solver_details) ? dmet.impurity_solver_details
    : (Array.isArray(dmet.impurity_calls) ? dmet.impurity_calls
      : ((dmet.native_evidence || {}).impurity_calls || []));
  const evidence = {calls: [], scfCalls: [], blockCalls: [], blockSummaries: [],
    convergence: [], lambda: [], callCount: null};
  let count = 0, countKnown = false, countMissing = false;
  const addCall = (call, fragment) => {
    if (!call || typeof call !== 'object') return;
    evidence.calls.push({...call, fragment_id: call.fragment_id ?? fragment});
    evidence.convergence.push(call.converged);
    if (Object.hasOwn(call, 'lambda_converged')) evidence.lambda.push(call.lambda_converged);
    else if (dmet.impurity_solver === 'ccsd') evidence.lambda.push(undefined);
    evidence.scfCalls.push(...(Array.isArray(call.preliminary_scf) ? call.preliminary_scf : []));
    const block = call.block2_details;
    if (block && typeof block === 'object') {
      evidence.blockSummaries.push(block);
      // Each flat native call contains a cumulative block2 summary. Select
      // only the matching current call; summing snapshots double counts MPS use.
      const history = Array.isArray(block.calls) ? block.calls : [];
      const current = history.find((item) => item.call === call.call)
        || (history.length && block.call_count === call.call ? history[history.length - 1] : null);
      evidence.blockCalls.push(current || {});
    } else if (dmet.impurity_solver === 'block2_dmrg') {
      evidence.blockCalls.push(call);
    }
  };
  (Array.isArray(details) ? details : []).forEach((detail, index) => {
    if (!detail || typeof detail !== 'object') return;
    const flat = Object.hasOwn(detail, 'call') || Array.isArray(detail.preliminary_scf)
      || Object.hasOwn(detail, 'block2_details');
    const fragment = detail.fragment_id ?? detail.impurity_index ?? (flat ? undefined : index);
    if (flat) {
      addCall(detail, fragment);
      count += 1; countKnown = true;
      return;
    }
    const calls = Array.isArray(detail.calls) ? detail.calls : null;
    const declaredCount = dmetFiniteNumber(detail.call_count);
    if (declaredCount !== null && Number.isInteger(declaredCount) && declaredCount >= 0) { count += declaredCount; countKnown = true; }
    else if (calls) { count += calls.length; countKnown = true; }
    else countMissing = true;
    if (calls && calls.length) {
      const before = evidence.convergence.length;
      calls.forEach((call) => addCall(call, fragment));
      // Older grouped summaries can report aggregate convergence without a
      // per-call flag. Preserve that evidence, but never override a failed call.
      if (typeof detail.converged === 'boolean' && calls.every((call) => typeof (call || {}).converged !== 'boolean')) {
        evidence.convergence.splice(before, evidence.convergence.length - before, detail.converged);
      }
    }
    else evidence.convergence.push(detail.converged);
    evidence.scfCalls.push(...(Array.isArray(detail.scf_calls) ? detail.scf_calls : []));
    if (Object.hasOwn(detail, 'lambda_converged')) evidence.lambda.push(detail.lambda_converged);
    else if (dmet.impurity_solver === 'ccsd' && !calls) evidence.lambda.push(undefined);
    if (dmet.impurity_solver === 'block2_dmrg') evidence.blockSummaries.push(detail);
  });
  evidence.callCount = countKnown && !countMissing ? count : null;
  return evidence;
}

function dmetCheckStatus(check) {
  if (['passed', 'failed', 'invalid'].includes(check.status)) return check.status;
  if (!check.id || !check.source || !['convergence', 'constraint'].includes(check.category)
      || check.observed === null || typeof check.observed === 'undefined') return 'invalid';
  const number = dmetFiniteNumber(check.observed), limit = dmetFiniteNumber(check.limit);
  let passed;
  if (check.operator === 'equal') {
    const expected = check.expected;
    if (expected === null || typeof expected !== typeof check.observed
        || !['number', 'boolean', 'string'].includes(typeof expected)
        || (typeof expected === 'number' && (number === null || dmetFiniteNumber(expected) === null))) return 'invalid';
    passed = check.observed === expected;
  } else if (check.operator === 'finite') passed = number !== null;
  else if (number === null || limit === null) return 'invalid';
  else if (check.operator === 'absolute_less_than') passed = Math.abs(number) < limit;
  else if (check.operator === 'less_than') passed = number < limit;
  else if (check.operator === 'less_than_or_equal') passed = number <= limit;
  else if (check.operator === 'greater_than_or_equal') passed = number >= limit;
  else return 'invalid';
  return passed ? 'passed' : 'failed';
}

function appendDmetDiagnosticRows(dmet, appendRow) {
  const missing = 'Not recorded';
  const evidence = normalizeDmetSolverEvidence(dmet);
  appendRow('DMET provider', dmet.provider || (dmet.provenance || {}).provider || missing);
  appendRow('DMET impurity convergence', dmetEvidenceStatus(evidence.convergence));
  appendRow('DMET impurity solves', evidence.callCount ?? missing);
  const smearing = dmet.smearing || {};
  const betaLabel = (value) => value === null ? '∞ (zero-temperature)' : String(value);
  if (Object.hasOwn(smearing, 'beta')) {
    appendRow('DMET β (lattice SCF / density fit)', betaLabel(smearing.beta));
    appendRow('Fermi smearing width (model-energy units)', dmetFiniteNumber(smearing.sigma));
  }
  if (dmet.impurity_solver === 'ccsd') {
    const betaCalls = evidence.scfCalls.filter((call) => Object.hasOwn(call, 'beta'));
    const betas = [...new Set(betaCalls.map((call) => betaLabel(call.beta)))];
    appendRow('CCSD impurity SCF β', betas.length
      ? betas.join(', ') + (betaCalls.length < evidence.scfCalls.length ? ` (partial evidence)` : '')
      : missing);
    const scfStatus = evidence.scfCalls.map((call) => call.accepted ?? call.converged);
    evidence.calls.forEach((call) => {
      if (call.scf_required !== false && !(Array.isArray(call.preliminary_scf) && call.preliminary_scf.length)) scfStatus.push(undefined);
    });
    appendRow('CCSD preliminary SCF', dmetEvidenceStatus(scfStatus));
    const gradients = evidence.scfCalls.filter((call) => dmetFiniteNumber(call.gradient_norm) !== null);
    appendRow('CCSD unshifted SCF gradient', gradients.length
      ? `max ${Math.max(...gradients.map((call) => call.gradient_norm)).toExponential(3)}; ${gradients.length}/${evidence.scfCalls.length} SCF calls recorded` : missing);
    const thresholds = [...new Set(gradients.map((call) => dmetFiniteNumber(call.gradient_tolerance)).filter((value) => value !== null))];
    appendRow('CCSD SCF gradient tolerance', thresholds.length ? thresholds.map((value) => value.toExponential(3)).join(', ') : null);
    const ratios = gradients.filter((call) => dmetFiniteNumber(call.gradient_tolerance) !== null && call.gradient_tolerance > 0)
      .map((call) => call.gradient_norm / call.gradient_tolerance);
    appendRow('CCSD SCF gradient / tolerance (max)', ratios.length ? Math.max(...ratios).toExponential(3) : null);
    const diis = [...new Set(evidence.scfCalls.map((call) => call.diis).filter(Boolean))];
    appendRow('CCSD impurity SCF DIIS', diis.length ? diis.join(', ') : null);
    appendRow('CCSD lambda convergence', dmetEvidenceStatus(evidence.lambda));
  }
  if (dmet.impurity_solver === 'block2_dmrg') {
    const summaries = evidence.blockSummaries;
    const recorded = (key) => summaries.map((item) => dmetFiniteNumber((item.convergence || {})[key]))
      .filter((value) => value !== null);
    const weights = recorded('final_discarded_weight');
    appendRow('DMRG impurity convergence', dmetEvidenceStatus(evidence.convergence));
    appendRow('DMRG impurity solves', evidence.callCount ?? missing);
    appendRow('DMRG energy convergence', dmetEvidenceStatus(summaries.map((item) => (item.convergence || {}).energy_converged)));
    appendRow('DMRG discarded-weight convergence', dmetEvidenceStatus(summaries.map((item) => (item.convergence || {}).discarded_weight_converged)));
    appendRow('DMRG final discarded weight', weights.length
      ? `${Math.max(...weights).toExponential(3)} (worst reported solve)` : missing);
    const dimensions = summaries.map((item) => dmetFiniteNumber(((item.convergence || {}).adaptive_schedule || {}).final_bond_dimension)
      ?? dmetFiniteNumber((item.bond_dimension_plan || {}).effective_max_bond_dimension)).filter((value) => value !== null);
    appendRow('DMRG maximum bond dimension', dimensions.length ? Math.max(...dimensions) : missing);
    const restartKnown = evidence.blockCalls.filter((call) => typeof call.restart_applied === 'boolean');
    const continued = restartKnown.filter((call) => call.restart_applied).length;
    const complete = evidence.callCount !== null && restartKnown.length === evidence.callCount;
    appendRow('DMRG MPS continuations', complete ? continued
      : (restartKnown.length ? `${continued} (${restartKnown.length}/${evidence.callCount ?? '?'} calls recorded)` : missing));
  }
  const muText = (value, infinite = false) => {
    const one = (item) => dmetFiniteNumber(item) !== null ? String(item)
      : (item === null && infinite ? 'empty/full-sector limit' : missing);
    return Array.isArray(value) ? value.map(one).join(', ') : one(value);
  };
  if (Object.hasOwn(dmet, 'chemical_potential')) {
    appendRow('Lattice Fermi level μ', muText(dmet.chemical_potential,
      (dmet.chemical_potential_convention || {}).null_lattice_fermi_level === 'empty_or_full_sector_infinite_limit'));
  }
  if (Object.hasOwn(dmet, 'impurity_chemical_potential_shift')) {
    appendRow('Impurity chemical-potential shift', muText(dmet.impurity_chemical_potential_shift));
  }
  const checks = Array.isArray(dmet.quality_checks) ? dmet.quality_checks
    : (Array.isArray(dmet.scientific_checks) ? dmet.scientific_checks : []);
  const required = checks.filter((check) => check && check.required !== false);
  const failed = required.filter((check) => dmetCheckStatus(check) !== 'passed');
  appendRow('DMET scientific checks', required.length
    ? `${required.length - failed.length}/${required.length} required checks passed` : missing);
  const labels = {dmet_energy_change: 'Energy change', dmet_mean_field_density_change: 'Mean-field density change',
    dmet_all_impurity_calls_converged: 'Impurity solver convergence', dmet_spin_particle_error: 'Particle count',
    dmet_spin_rdm2_contractions: '2RDM consistency', dmet_physical_energy_reconstruction: 'Energy accounting'};
  const explain = (check) => {
    const name = labels[check.id] || prettifyDiagnosticKey(check.id);
    const relations = {absolute_less_than: '|value| <', less_than: '<', less_than_or_equal: '≤', greater_than_or_equal: '≥', equal: '='};
    const bound = check.operator === 'equal' ? check.expected : check.limit;
    const comparison = Object.hasOwn(relations, check.operator)
      ? `; requires ${relations[check.operator]} ${bound == null ? missing : String(bound)}` : '';
    const invalid = dmetCheckStatus(check) === 'invalid' && check.observed != null
      ? `${check.message || 'invalid evidence'}; ` : '';
    return `${name}: ${invalid}${check.observed == null ? missing : dmetEvidenceValue(check.observed)}${comparison}`;
  };
  const failures = failed.map(explain);
  evidence.calls.forEach((call) => {
    if (call.error) failures.push(`${call.fragment_id != null ? `${call.fragment_id}, ` : ''}solve ${call.call ?? '?'}: ${call.error}`);
  });
  if (dmet.message) failures.push(dmet.message);
  appendRow('DMET failed / missing evidence', [...new Set(failures)].join('; ') || null);
  const diagnostics = checks.filter((check) => check && check.required === false && dmetCheckStatus(check) !== 'passed');
  appendRow('DMET diagnostics (not required for convergence)', diagnostics.map(explain).join('; ') || null);
}

function renderSummary(payload) {
  const rows = [];
  const notes = [];
  const appendRow = (label, value) => {
    if (value === null || typeof value === 'undefined') {
      return;
    }
    const text = Array.isArray(value) ? value.join(', ') : String(value);
    if (!text.trim()) {
      return;
    }
    rows.push([label, text]);
  };
  const appendPreparationMetaRows = () => {
    if (lastPreparationMeta && lastPreparationMeta.applied_defaults && lastPreparationMeta.applied_defaults.length) {
      appendRow(t('summaryDefaultsLabel'), lastPreparationMeta.applied_defaults.map((item) => formatDefaultEntry(item)).join('; '));
    }
    if (lastPreparationMeta && lastPreparationMeta.generated_fields && lastPreparationMeta.generated_fields.length) {
      appendRow(t('summaryGeneratedLabel'), lastPreparationMeta.generated_fields.join(', '));
    }
    if (lastPreparationMeta && lastPreparationMeta.precision_note) {
      appendRow(t('summaryPrecisionLabel'), lastPreparationMeta.precision_note);
    }
  };
  renderStatus(payload.execution_status || 'unknown');
  renderStats(payload);
  const taskSpec = payload.task_spec || {};
  const system = taskSpec.system || {};
  const method = taskSpec.method || {};
  const analysis = taskSpec.analysis || {};
  const taskType = taskSpec.task_type || (payload.structured_results && payload.structured_results.task_type) || 'molecular';
  const modelHamiltonian = taskSpec.model_hamiltonian || {};
  const periodic = taskSpec.periodic || {};
  const solver = taskSpec.solver || {};
  const calculationRole = payload.calculation_role || 'calculation';
  const isActiveSpaceProbe = calculationRole === 'active_space_probe';
  if (taskType !== 'model_hamiltonian' && lastPreparationMeta && lastPreparationMeta.request_summary) {
    appendRow(t('summaryRequestLabel'), lastPreparationMeta.request_summary);
  }
  if (taskType !== 'model_hamiltonian') {
    appendPreparationMetaRows();
  }
  if (payload.analysis_summary && !isModelHamiltonianCompletionSummary(payload.analysis_summary)) {
    notes.push(payload.analysis_summary);
  }
  if (taskType === 'model_hamiltonian') {
    const results = payload.structured_results || {};
    appendRow('Task type', 'Model Hamiltonian');
    appendRow('Model', results.model || modelHamiltonian.model);
    appendRow('Representation', results.representation);
    if (modelHamiltonian.input_file) {
      const baseWorkDir = payload.work_dir || effectiveWorkDir();
      appendRow('Input file', pathRelativeToWorkDir(modelHamiltonian.input_file, baseWorkDir));
    }
    if (solver.name) {
      appendRow('Solver', String(solver.name).toUpperCase());
    }
    if (results.norb !== null && typeof results.norb !== 'undefined') {
      appendRow('norb', results.norb);
    }
    if (results.nelec !== null && typeof results.nelec !== 'undefined') {
      appendRow('nelec', formatTupleValue(results.nelec));
    }
    appendRow('Electrons per cell', results.electrons_per_cell);
    appendRow('Filling per orbital', results.filling);
    appendRow('k-mesh', Array.isArray(results.kmesh) ? results.kmesh.join(' x ') : results.kmesh);
    appendRow('k-points', results.kpoint_count);
    if (results.band_gap !== null && typeof results.band_gap !== 'undefined') {
      appendRow('Band gap', `${results.band_gap} ${results.energy_unit || 'a.u.'}`);
    }
    if (results.direct_gap !== null && typeof results.direct_gap !== 'undefined') {
      appendRow('Direct gap', `${results.direct_gap} ${results.energy_unit || 'a.u.'}`);
    }
    if (results.fermi_energy !== null && typeof results.fermi_energy !== 'undefined') {
      appendRow('Fermi energy', `${results.fermi_energy} ${results.energy_unit || 'a.u.'}`);
    }
    if (results.bandwidth !== null && typeof results.bandwidth !== 'undefined') {
      appendRow('Bandwidth', `${results.bandwidth} ${results.energy_unit || 'a.u.'}`);
    }
    if (results.is_metal !== null && typeof results.is_metal !== 'undefined') {
      appendRow('Metallic', results.is_metal ? 'yes' : 'no');
    }
    const interactionTreatment = results.interaction_treatment;
    if (interactionTreatment && interactionTreatment.status === 'recorded_not_applied') {
      appendRow('Interaction treatment', 'U/V recorded, not applied by tight binding');
    }
    if (results.site_count !== null && typeof results.site_count !== 'undefined') {
      appendRow('Sites', results.site_count);
    }
    if (results.bond_count !== null && typeof results.bond_count !== 'undefined') {
      appendRow('Bonds', results.bond_count);
    }
    appendPreparationMetaRows();
  }
  if (taskType === 'periodic') {
    const results = payload.structured_results || {};
    const structure = results.periodic_structure && typeof results.periodic_structure === 'object'
      ? results.periodic_structure
      : {};
    const standardization = results.periodic_standardization && typeof results.periodic_standardization === 'object'
      ? results.periodic_standardization
      : {};
    const numerics = results.periodic_numerics && typeof results.periodic_numerics === 'object'
      ? results.periodic_numerics
      : {};
    const kpoints = numerics.kpoints && typeof numerics.kpoints === 'object' ? numerics.kpoints : {};
    const densityFitting = results.density_fitting && typeof results.density_fitting === 'object'
      ? results.density_fitting
      : (numerics.density_fitting || {});
    const smearing = results.smearing && typeof results.smearing === 'object'
      ? results.smearing
      : (numerics.smearing || {});
    appendRow('Task type', 'Periodic electronic structure');
    appendRow('Formula', structure.formula);
    appendRow('Atoms per cell', structure.atom_count);
    if (structure.cell_role === 'seekpath_standardized_primitive') {
      appendRow(
        'Calculation cell',
        'SeeK-path standardized primitive cell'
      );
      appendRow(
        'Input / primitive atoms',
        `${standardization.input_atom_count ?? ''} / ${standardization.primitive_atom_count ?? structure.atom_count ?? ''}`
      );
      if (standardization.volume_original_wrt_primitive !== null
          && typeof standardization.volume_original_wrt_primitive !== 'undefined') {
        appendRow(
          'Input / primitive volume',
          Number(standardization.volume_original_wrt_primitive).toFixed(4)
        );
      }
      appendRow(
        'SeeK-path convention',
        `${standardization.recipe || 'hpkot'} / symprec=${standardization.symprec_angstrom ?? ''} Angstrom`
      );
    }
    if (structure.source_site_count !== null && typeof structure.source_site_count !== 'undefined') {
      appendRow('Source sites', structure.source_site_count);
    }
    if (structure.space_group_symbol || structure.space_group_number) {
      appendRow(
        structure.cell_role === 'seekpath_standardized_primitive'
          ? 'Effective space group'
          : 'Source space group',
        `${structure.space_group_symbol || ''}${structure.space_group_number ? ` (#${structure.space_group_number})` : ''}`.trim()
      );
    }
    appendRow(
      'Normalized symmetry',
      structure.symmetry_expanded ? 'Expanded to P1' : 'P1'
    );
    appendRow('Structure format', String(periodic.structure_format || structure.source_format || '').toUpperCase());
    appendRow(
      'Lattice lengths',
      structure.lattice_lengths_angstrom ? `${formatPeriodicNumberList(structure.lattice_lengths_angstrom)} Angstrom` : null
    );
    appendRow(
      'Cell volume',
      typeof structure.cell_volume_angstrom3 !== 'undefined'
        ? `${Number(structure.cell_volume_angstrom3).toFixed(4)} Angstrom^3`
        : null
    );
    appendRow('Basis set', results.basis || periodic.basis);
    appendRow('Pseudopotential', results.pseudo || periodic.pseudo);
    if (method.name || results.method) {
      const methodName = String(method.name || results.method).toUpperCase();
      const methodXc = method.xc || results.xc;
      appendRow('Method', methodXc ? `${methodName} / ${methodXc}` : methodName);
    }
    const kmesh = results.kmesh || periodic.kmesh;
    appendRow('k-mesh', Array.isArray(kmesh) ? kmesh.join(' x ') : kmesh);
    appendRow(
      'k-point scheme / shift',
      `${results.kpoint_scheme || kpoints.scheme || periodic.kpoint_scheme || ''} / ${formatPeriodicNumberList(results.kpoint_shift || kpoints.shift_mesh_steps || periodic.kpoint_shift, 3)}`
    );
    appendRow('k-points', results.kpoint_count);
    if (typeof numerics.precision !== 'undefined') {
      appendRow('Integral precision', numerics.precision);
    }
    if (Array.isArray(numerics.fft_mesh)) {
      appendRow(
        'Effective FFT mesh',
        `${numerics.fft_mesh.join(' x ')} (${numerics.fft_mesh_source || 'automatic'})`
      );
    }
    if (densityFitting.method) {
      appendRow(
        'Density fitting',
        `${String(densityFitting.method).toUpperCase()}${densityFitting.auxbasis ? ` / ${densityFitting.auxbasis}` : ''}`
      );
    }
    if (numerics.exxdiv) {
      appendRow('Exact-exchange divergence', numerics.exxdiv);
    }
    if (smearing.method && smearing.method !== 'none') {
      appendRow(
        'Occupation smearing',
        `${smearing.method} / sigma=${smearing.sigma} Ha${smearing.fix_spin ? ' / fixed spin' : ''}`
      );
      if (smearing.free_energy !== null && typeof smearing.free_energy !== 'undefined') {
        appendRow('Smearing free energy', `${smearing.free_energy} Ha/cell`);
      }
      if (smearing.zero_temperature_energy !== null && typeof smearing.zero_temperature_energy !== 'undefined') {
        appendRow('Zero-temperature extrapolated energy', `${smearing.zero_temperature_energy} Ha/cell`);
      }
    }
    if (analysis.outputs && analysis.outputs.length) {
      appendRow('Analysis outputs', analysis.outputs.join(', '));
    }
    appendRow('Charge / Spin', `${system.charge ?? 0} / ${system.spin ?? 0}`);
    if (results.reference) {
      appendRow('Reference', String(results.reference).toUpperCase());
    } else if (typeof method.restricted === 'boolean') {
      appendRow('Reference', method.restricted ? 'Restricted' : 'Unrestricted');
    }
    if (results.band_structure_status) {
      appendRow(
        'Band structure',
        results.band_structure_status === 'completed'
          ? `${results.band_path_mode || 'auto'} / ${results.band_path || ''} / ${results.band_path_point_count || 0} points`
          : results.band_structure_status
      );
    }
  }
  if (taskType === 'molecular' && system.atom) {
    appendRow('System', system.atom);
  }
  if (taskType === 'molecular' && system.basis) {
    appendRow('Basis set', system.basis);
  }
  if (taskType === 'molecular' && isActiveSpaceProbe) {
    const activeSpace = taskSpec.active_space || {};
    appendRow('Calculation role', 'Active-space probe');
    if (activeSpace.target_method) {
      appendRow('Target method', String(activeSpace.target_method).toUpperCase());
    }
    if (activeSpace.target_solver) {
      appendRow('Target solver', activeSpaceSolverLabel(activeSpace.target_solver));
    }
  }
  if (taskType === 'molecular' && method.name) {
    let methodLabel = method.name.toUpperCase();
    if (method.name === 'dft' && method.xc) {
      methodLabel += ` / ${method.xc}`;
    }
    appendRow(
      isActiveSpaceProbe ? 'Probe method' : 'Method',
      methodLabel
    );
  }
  if (taskType === 'molecular' && (resultsSolverName(payload.structured_results) || solver.name)
      && (method.name === 'casci' || method.name === 'casscf')) {
    appendRow(
      'Solver',
      activeSpaceSolverLabel(resultsSolverName(payload.structured_results) || solver.name)
    );
  }
  if (taskType === 'molecular' && analysis.outputs && analysis.outputs.length) {
    appendRow('Analysis outputs', analysis.outputs.join(', '));
  }
  if (taskType === 'molecular' && payload.structured_results
      && payload.structured_results.scf_algorithm
      && payload.structured_results.scf_algorithm !== 'standard') {
    appendRow('SCF algorithm', String(payload.structured_results.scf_algorithm).toUpperCase());
  }
  if (taskType === 'molecular' && (typeof system.charge !== 'undefined' || typeof system.spin !== 'undefined')) {
    appendRow('Charge / Spin', `${system.charge ?? 0} / ${system.spin ?? 0}`);
  }
  if (taskType === 'molecular' && (method.name === 'casci' || method.name === 'casscf')) {
    const molecularResults = payload.structured_results || {};
    const initialReference = molecularResults.initial_reference || molecularResults.reference || 'uhf';
    const casReference = molecularResults.cas_reference
      || (molecularResults.cas_result && molecularResults.cas_result.reference)
      || (method.restricted ? ((system.spin ?? 0) === 0 ? 'rhf' : 'rohf') : 'uhf');
    appendRow('Initial reference', String(initialReference).toUpperCase());
    appendRow(
      'CAS reference',
      `${String(casReference).toUpperCase()}${molecularResults.cas_spin_adapted === false ? '' : ' (spin-adapted)'}`
    );
  } else if (taskType === 'molecular' && typeof method.restricted === 'boolean') {
    appendRow('Reference', method.restricted ? 'Restricted' : 'Unrestricted');
  }
  if (payload.structured_results
      && payload.structured_results.energy !== undefined
      && payload.structured_results.energy !== null) {
    const energyUnit = payload.structured_results.energy_unit || (taskType === 'model_hamiltonian' ? 'a.u.' : 'Ha');
    const energyLabel = taskType === 'periodic'
      ? 'Energy per cell'
      : payload.structured_results.energy_kind === 'noninteracting_band_energy_per_cell'
      ? 'Band energy per cell'
      : payload.structured_results.energy_kind === 'cas_energy'
      ? 'CAS energy'
      : 'Total energy';
    appendRow(energyLabel, `${payload.structured_results.energy} ${energyUnit}`);
  }
  if (taskType === 'model_hamiltonian' && payload.structured_results) {
    if (payload.structured_results.energy_over_abs_t !== null
        && typeof payload.structured_results.energy_over_abs_t !== 'undefined') {
      appendRow('Energy / mean |t|', Number(payload.structured_results.energy_over_abs_t).toFixed(6));
    }
    if (payload.structured_results.energy_per_site_over_abs_t !== null
        && typeof payload.structured_results.energy_per_site_over_abs_t !== 'undefined') {
      appendRow(
        'Energy per site / mean |t|',
        Number(payload.structured_results.energy_per_site_over_abs_t).toFixed(6)
      );
    }
    const dmet = payload.structured_results.dmet_result;
    if (dmet && typeof dmet === 'object') {
      const dmetConfiguration = dmet.configuration && typeof dmet.configuration === 'object'
        ? dmet.configuration
        : {};
      if (dmet.energy_per_site !== null && typeof dmet.energy_per_site !== 'undefined') {
        appendRow('DMET energy per site', `${dmet.energy_per_site} ${payload.structured_results.energy_unit || 'a.u.'}`);
      }
      const localObservables = (
        payload.structured_results.dmet_local_observables
        && typeof payload.structured_results.dmet_local_observables === 'object'
      )
        ? payload.structured_results.dmet_local_observables
        : ((dmet.local_observables && typeof dmet.local_observables === 'object')
          ? dmet.local_observables
          : {});
      if (localObservables.status === 'available') {
        const coverage = localObservables.coverage && typeof localObservables.coverage === 'object'
          ? localObservables.coverage
          : {};
        const coveredValue = (value, count, total) => {
          const numeric = dmetFiniteNumber(value);
          if (numeric === null) return null;
          const covered = dmetFiniteNumber(count);
          const available = dmetFiniteNumber(total);
          const suffix = Number.isFinite(covered) && Number.isFinite(available) && available > 0
            ? ` (${covered}/${available} covered)`
            : '';
          return `${numeric.toFixed(6)}${suffix}`;
        };
        const density = Array.isArray(localObservables.density)
          ? localObservables.density.map(dmetFiniteNumber).filter((value) => value !== null)
          : [];
        if (density.length) {
          appendRow(
            'Local density range',
            `${Math.min(...density).toFixed(6)} to ${Math.max(...density).toFixed(6)}`
          );
        }
        const magnetization = Array.isArray(localObservables.local_magnetization)
          ? localObservables.local_magnetization.map(dmetFiniteNumber).filter((value) => value !== null).map(Math.abs)
          : [];
        if (magnetization.length) {
          appendRow('Maximum |local magnetization|', Math.max(...magnetization).toFixed(6));
        }
        appendRow(
          'Mean double occupancy',
          coveredValue(
            localObservables.mean_double_occupancy,
            coverage.double_occupancy_site_count,
            coverage.site_count
          )
        );
        appendRow(
          'Nearest-neighbor spin correlation',
          coveredValue(
            localObservables.nearest_neighbor_spin_correlation,
            coverage.spin_correlation_bond_term_count,
            coverage.bond_term_count
          )
        );
        appendRow(
          'Nearest-neighbor charge correlation',
          coveredValue(
            localObservables.nearest_neighbor_charge_correlation,
            coverage.charge_correlation_bond_term_count,
            coverage.bond_term_count
          )
        );
        appendRow(
          'Nearest-neighbor one-body coherence',
          coveredValue(
            localObservables.mean_nearest_neighbor_one_body_coherence,
            coverage.bond_term_count,
            coverage.bond_term_count
          )
        );
        const sublattice = localObservables.sublattice_order
          && typeof localObservables.sublattice_order === 'object'
          ? localObservables.sublattice_order
          : {};
        appendRow(
          'Sublattice charge imbalance',
          dmetFiniteNumber(sublattice.charge_imbalance) !== null
            ? Number(sublattice.charge_imbalance).toFixed(6)
            : null
        );
        appendRow(
          'Staggered magnetization',
          dmetFiniteNumber(sublattice.staggered_magnetization) !== null
            ? Number(sublattice.staggered_magnetization).toFixed(6)
            : null
        );
      }
      appendRow('DMET execution mode', dmetConfiguration.execution_mode === 'finite_graph'
        ? 'Finite graph fragment partition'
        : (dmetConfiguration.execution_mode === 'translational' ? 'Translated fragment' : null));
      appendRow('DMET translation source', dmetConfiguration.translation_backend === 'builder_primitive_cell'
        ? 'Audited Builder primitive cell'
        : (dmetConfiguration.translation_backend === 'native_lattice' ? 'Native lattice template' : null));
      appendRow('DMET partition rationale', dmetConfiguration.execution_mode_reason);
      const dmetFragments = Array.isArray(dmet.fragments) ? dmet.fragments : [];
      const fragmentSummary = dmetFragments.length
        ? dmetFragments.map((fragment, index) => {
          const label = fragment.label || fragment.fragment_id || `Fragment ${index + 1}`;
          const sites = Array.isArray(fragment.site_ids) ? fragment.site_ids.join(', ') : '';
          return sites ? `${label} [sites ${sites}]` : label;
        }).join('; ')
        : (Array.isArray(dmetConfiguration.impurity_shape)
          ? dmetConfiguration.impurity_shape.join(' x ')
          : null);
      appendRow('DMET fragments', fragmentSummary);
      appendRow(
        'DMET impurity solver',
        dmet.impurity_solver === 'block2_dmrg'
          ? 'block2 DMRG'
          : (dmet.impurity_solver ? String(dmet.impurity_solver).toUpperCase() : null)
      );
      appendDmetDiagnosticRows(dmet, appendRow);
      const dmetBath = dmet.bath && typeof dmet.bath === 'object' ? dmet.bath : {};
      appendRow('DMET bath interactions', dmetBath.interacting_bath === true
        ? 'Interacting'
        : (dmetBath.interacting_bath === false ? 'Noninteracting approximation' : null));
      const initialVcor = dmet.initial_correlation_potential
        && typeof dmet.initial_correlation_potential === 'object'
        ? dmet.initial_correlation_potential
        : {};
      appendRow('DMET initial correlation potential', initialVcor.strategy === 'zero'
        ? 'Zero auxiliary correction'
        : initialVcor.strategy);
      const referenceDensityInitialization = dmet.reference_density_initialization
        && typeof dmet.reference_density_initialization === 'object'
        ? dmet.reference_density_initialization
        : {};
      appendRow(
        'DMET initial spin density',
        referenceDensityInitialization.label || (
          referenceDensityInitialization.strategy
            ? String(referenceDensityInitialization.strategy).toUpperCase()
            : null
          )
      );
      appendRow('DMET spin-density bias', referenceDensityInitialization.bias_kind === 'staggered_spin_density'
        ? referenceDensityInitialization.applied_bias
        : null);
      appendRow('DMET reference', dmetConfiguration.reference === 'unrestricted'
        ? 'Unrestricted'
        : dmetConfiguration.reference);
      const dmetSpinReference = dmet.spin_reference && typeof dmet.spin_reference === 'object'
        ? dmet.spin_reference
        : {};
      const dmetLibdmetSz = dmetFiniteNumber(dmetSpinReference.libdmet_sz);
      const dmetPhysicalSz = dmetFiniteNumber(dmetSpinReference.total_sz);
      const dmetNalpha = dmetFiniteNumber(dmetSpinReference.nalpha);
      const dmetNbeta = dmetFiniteNumber(dmetSpinReference.nbeta);
      if (Number.isFinite(dmetLibdmetSz) && Number.isFinite(dmetPhysicalSz)) {
        const particleSector = Number.isFinite(dmetNalpha) && Number.isFinite(dmetNbeta)
          ? `Nalpha=${dmetNalpha}, Nbeta=${dmetNbeta}; `
          : '';
        appendRow('DMET spin sector', `${particleSector}libDMET Sz=${dmetLibdmetSz}; physical Sz=${dmetPhysicalSz}`);
      }
      const impuritySectors = dmetFragments.map((fragment, index) => {
        const sector = fragment.impurity_spin_sector && typeof fragment.impurity_spin_sector === 'object'
          ? fragment.impurity_spin_sector
          : null;
        if (!sector) return null;
        const label = fragment.label || fragment.fragment_id || `Fragment ${index + 1}`;
        return `${label}: Nalpha=${sector.nalpha}, Nbeta=${sector.nbeta}, libDMET Sz=${sector.libdmet_sz}`;
      }).filter(Boolean).join('; ');
      if (impuritySectors) {
        appendRow('DMET impurity spin sectors', impuritySectors);
      }
      if (dmetConfiguration.reference === 'unrestricted' && dmetFragments.length) {
        const spinSummary = dmetFragments.map((fragment, index) => {
          const label = fragment.label || fragment.fragment_id || `Fragment ${index + 1}`;
          const spin = fragment.spin_population && typeof fragment.spin_population === 'object'
            ? fragment.spin_population
            : {};
          const alpha = dmetFiniteNumber(spin.alpha_electron_count);
          const beta = dmetFiniteNumber(spin.beta_electron_count);
          const maximum = dmetFiniteNumber(spin.maximum_absolute_local_magnetization);
          if (![alpha, beta, maximum].every(Number.isFinite)) return null;
          return `${label}: Nalpha=${alpha.toFixed(4)}, Nbeta=${beta.toFixed(4)}, max |nalpha-nbeta|=${maximum.toFixed(4)}`;
        }).filter(Boolean).join('; ');
        appendRow('DMET fragment spin populations', spinSummary || null);
      }
      appendRow('DMET converged', dmet.converged === true ? 'yes' : (dmet.converged === false ? 'no' : null));
      if (dmet.iteration_history && typeof dmet.iteration_history === 'object') {
        appendRow('DMET iterations', dmet.iteration_history.iteration_count);
        const convergence = dmet.iteration_history.convergence_contract;
        if (convergence && typeof convergence === 'object') {
          const energyTolerance = dmetFiniteNumber(convergence.energy_tolerance);
          const densityTolerance = dmetFiniteNumber(convergence.density_tolerance);
          if (Number.isFinite(energyTolerance) && Number.isFinite(densityTolerance)) {
            appendRow(
              'DMET convergence criteria',
              `|dE| < ${energyTolerance.toExponential(1)}; max |d1RDM| < ${densityTolerance.toExponential(1)}`
            );
          }
        }
        const records = Array.isArray(dmet.iteration_history.records)
          ? dmet.iteration_history.records
          : [];
        const finalRecord = records.length ? records[records.length - 1] : null;
        if (finalRecord) {
          const energyChange = dmetFiniteNumber(finalRecord.energy_change);
          const densityChange = dmetFiniteNumber(finalRecord.mean_field_rdm1_change_max_abs);
          if (Number.isFinite(energyChange) && Number.isFinite(densityChange)) {
            appendRow(
              'Final DMET changes',
              `dE=${energyChange.toExponential(3)}; max |d1RDM|=${densityChange.toExponential(3)}`
            );
          }
        }
      }
    }
  }
  if (taskType === 'periodic' && payload.structured_results) {
    const periodicDmet = payload.structured_results.periodic_dmet;
    if (periodicDmet && typeof periodicDmet === 'object') {
      appendRow('DMET impurity solver', periodicDmet.impurity_solver ? String(periodicDmet.impurity_solver).toUpperCase() : null);
      appendRow('DMET converged', periodicDmet.converged === true ? 'yes' : (periodicDmet.converged === false ? 'no' : null));
      appendRow('DMET iterations', (periodicDmet.iteration_history || {}).iteration_count);
      appendDmetDiagnosticRows(periodicDmet, appendRow);
    }
    const gw = payload.structured_results.gw_result;
    if (gw && typeof gw === 'object') {
      appendRow('GW status', gw.status || 'completed');
      appendRow('GW reference', gw.reference_method ? String(gw.reference_method).toUpperCase() : null);
      appendRow(
        'Reference SCF converged',
        payload.structured_results.reference_converged === true
          ? 'yes'
          : (payload.structured_results.reference_converged === false ? 'no' : null)
      );
      if (gw.quasiparticle_gap !== null && typeof gw.quasiparticle_gap !== 'undefined') {
        appendRow('GW quasiparticle gap', `${gw.quasiparticle_gap} Ha`);
      }
      appendRow('GW k points', gw.kpoint_count);
      appendRow('GW orbitals', gw.orbital_count);
      appendRow(
        'GW total energy',
        gw.energy_available === false ? 'not provided by the current fcDMFT adapter' : null
      );
    }
    const dmft = payload.structured_results.dmft_result;
    if (dmft && typeof dmft === 'object') {
      const isGwDmft = String(dmft.method || '').toLowerCase().replace('-', '_') === 'gw_dmft';
      const referenceLabel = isGwDmft ? 'DFT reference converged' : 'HF reference converged';
      appendRow(referenceLabel, payload.structured_results.reference_converged === true ? 'yes' : 'no');
      if (payload.structured_results.reference_energy !== null
          && typeof payload.structured_results.reference_energy !== 'undefined') {
        appendRow(`${isGwDmft ? 'DFT' : 'HF'} mean-field reference energy`, `${payload.structured_results.reference_energy} Ha/cell`);
      }
      appendRow(`${isGwDmft ? 'GW+DMFT' : 'HF+DMFT'} converged`, dmft.converged === true ? 'yes' : 'no');
      appendRow('DMFT impurity solver', dmft.impurity_solver ? String(dmft.impurity_solver).toUpperCase() : null);
      appendRow('Correlated orbitals', dmft.localized_orbital_count);
      if (dmft.ncore !== null && typeof dmft.ncore !== 'undefined'
          && dmft.nval !== null && typeof dmft.nval !== 'undefined') {
        appendRow('Correlated window', `[${dmft.ncore}, ${dmft.nval})`);
      }
      appendRow(
        'DMFT bath',
        dmft.nbath !== null && typeof dmft.nbath !== 'undefined'
          ? `${dmft.nbath} orbitals / ${dmft.bath_discretization || 'unspecified'}`
          : null
      );
      appendRow('DMFT maximum iterations', dmft.max_iterations);
      appendRow('DMFT hybridization tolerance', dmft.convergence_tolerance);
      if (dmft.chemical_potential !== null && typeof dmft.chemical_potential !== 'undefined') {
        appendRow('DMFT chemical potential', `${dmft.chemical_potential} Ha`);
      }
      appendRow('Initial hybridization norm', dmft.initial_hybridization_norm);
      const resources = dmft.runtime_resources && typeof dmft.runtime_resources === 'object'
        ? dmft.runtime_resources
        : {};
      if (resources.n_threads || resources.max_memory_mb) {
        appendRow(
          'DMFT resources',
          `${resources.n_threads || '?'} threads / ${resources.max_memory_mb || '?'} MB`
        );
      }
      appendRow(
        'DMFT total energy',
        dmft.energy_available === false ? 'not provided by the current fcDMFT adapter' : null
      );
    }
  }
  if (payload.structured_results && payload.structured_results.post_cas_results && payload.structured_results.post_cas_results.sc_nevpt2) {
    const scNevpt2 = payload.structured_results.post_cas_results.sc_nevpt2;
    if (scNevpt2.status === 'skipped') {
      appendRow('SC-NEVPT2 correction', scNevpt2.reason ? `Skipped. ${scNevpt2.reason}` : 'Skipped');
    } else if (scNevpt2.correction_energy !== null && typeof scNevpt2.correction_energy !== 'undefined') {
      appendRow('SC-NEVPT2 correction', `${scNevpt2.correction_energy} Ha`);
    }
  }
  if (payload.structured_results && payload.structured_results.final_method) {
    appendRow('Final method', payload.structured_results.final_method);
  }
  if (payload.structured_results && payload.structured_results.final_energy !== null && typeof payload.structured_results.final_energy !== 'undefined') {
    const finalEnergyUnit = payload.structured_results.energy_unit || 'Ha';
    appendRow('Final energy', `${payload.structured_results.final_energy} ${finalEnergyUnit}`);
  }
  if (payload.structured_results && payload.structured_results.converged !== undefined) {
    const hasDmftResult = taskType === 'periodic'
      && payload.structured_results.dmft_result
      && typeof payload.structured_results.dmft_result === 'object';
    const hasPeriodicDmet = taskType === 'periodic' && payload.structured_results.periodic_dmet;
    const hasGwResult = taskType === 'periodic'
      && payload.structured_results.gw_result
      && typeof payload.structured_results.gw_result === 'object';
    const isMolecularCas = taskType === 'molecular'
      && (method.name === 'casci' || method.name === 'casscf');
    const hasSeparateSolver = taskType === 'molecular' && !isMolecularCas
      && typeof payload.structured_results.solver_converged === 'boolean';
    const convergenceLabel = taskType === 'model_hamiltonian'
      ? 'Solver converged'
      : (isMolecularCas
        ? `${String(method.name).toUpperCase()} converged`
        : ((hasDmftResult || hasGwResult || hasPeriodicDmet) ? null : `SCF converged`));
    if (hasSeparateSolver) {
      const { reference_converged, solver_converged } = payload.structured_results;
      if (typeof reference_converged === 'boolean') appendRow('SCF converged', reference_converged ? 'yes' : 'no');
      appendRow(`${String(method.name).toUpperCase()} converged`, solver_converged ? 'yes' : 'no');
    } else if (convergenceLabel) {
      appendRow(convergenceLabel, payload.structured_results.converged ? 'yes' : 'no');
    }
    if (isMolecularCas && payload.structured_results.reference_converged !== undefined) {
      const warningOnly = payload.structured_results.reference_status
        && payload.structured_results.reference_status.affects_task_status === false
        && payload.structured_results.reference_converged === false;
      appendRow(
        'Initial reference converged',
        `${payload.structured_results.reference_converged ? 'yes' : 'no'}${warningOnly ? ' (warning only)' : ''}`
      );
    }
  }
  if (taskType === 'model_hamiltonian' && payload.structured_results && payload.structured_results.reference_converged !== undefined && payload.structured_results.reference_converged !== null) {
    appendRow('Reference SCF converged', payload.structured_results.reference_converged ? 'yes' : 'no');
  }
  const displayedGap = payload.structured_results
    ? (taskType === 'periodic' ? payload.structured_results.band_gap : payload.structured_results.gap)
    : null;
  const channels = payload.structured_results?.frontier_orbitals?.spin_channels;
  if (channels?.alpha) {
    for (const [spin, edges] of Object.entries(channels)) {
      appendRow(`SCF gap (${spin})`, edges.gap == null ? 'Unavailable' : `${edges.gap} Ha`);
    }
  } else if (displayedGap !== undefined && displayedGap !== null) {
    const gapLabel = taskType === 'periodic'
      ? 'Mean-field band gap'
      : channels ? 'SCF gap' : 'Gap';
    appendRow(gapLabel, `${displayedGap} Ha`);
  }
  if (taskType === 'periodic' && payload.structured_results) {
    const results = payload.structured_results;
    if (results.direct_gap !== undefined && results.direct_gap !== null) {
      appendRow('Direct band gap', `${results.direct_gap} Ha`);
    }
    if (results.gap_type) {
      appendRow('Gap character', results.gap_type);
    }
    if (typeof results.is_metal === 'boolean') {
      appendRow('Electronic character', results.is_metal
        ? 'metallic / fractionally occupied'
        : 'insulating / semiconducting');
    }
    if (results.valence_band_max !== undefined && results.valence_band_max !== null) {
      appendRow('Valence-band maximum', `${results.valence_band_max} Ha`);
    }
    if (results.conduction_band_min !== undefined && results.conduction_band_min !== null) {
      appendRow('Conduction-band minimum', `${results.conduction_band_min} Ha`);
    }
  }
  if (taskType === 'periodic' && payload.structured_results && payload.structured_results.fermi_energy !== undefined && payload.structured_results.fermi_energy !== null) {
    appendRow('Fermi level', `${payload.structured_results.fermi_energy} Ha`);
    const fermiBySpin = payload.structured_results.fermi_energy_by_spin;
    if (fermiBySpin && typeof fermiBySpin === 'object' && Object.keys(fermiBySpin).length > 1) {
      appendRow(
        'Fermi level by spin',
        Object.entries(fermiBySpin).map(([spin, value]) => `${spin}=${value} Ha`).join(', ')
      );
    }
    appendRow(
      'Fermi convention',
      payload.structured_results.fermi_energy_source === 'pyscf_get_fermi_smearing_chemical_potential'
        ? 'PySCF get_fermi; smearing chemical potential'
        : payload.structured_results.fermi_energy_source === 'pyscf_get_fermi_vbm_convention'
          ? 'PySCF get_fermi; VBM for integer occupations'
          : 'VBM fallback'
    );
  }
  if (payload.structured_results && payload.structured_results.dipole) {
    const source = payload.structured_results.dipole_source;
    appendRow(source === 'scf_reference_1rdm' ? 'SCF reference dipole' : 'Dipole',
      `${payload.structured_results.dipole.join(', ')} D`);
  }
  if (payload.result_analysis) {
    notes.push(payload.result_analysis);
  }
  renderTableWithNotes('summary', ['Item', 'Value'], rows, notes, t('summaryEmpty'), 'compact');
  renderStrongCorrelationDiagnostics(payload.structured_results);
  renderActiveSpaceAudit(payload.structured_results);
  renderTargetedStateEnergies(payload.structured_results);
  renderBlock2Analysis(payload.structured_results);
  renderStructuredResults(payload.structured_results);
  setPre(
    'llm-result-analysis',
    payload.result_analysis || (llmResultAnalysisAvailable() ? t('llmResultAnalysisEmpty') : t('llmResultAnalysisUnavailable'))
  );
  renderDefaultsAndRetries(payload);
  renderDiagnostics(payload);
  renderAttempts(payload);
  renderRawOutputs(payload);
  setAnalyzeState(false);
  renderWikiExtractionControls();
}

function renderPreparationState(payload) {
  const hasApproval = Boolean(payload.approval);
  const preparationStatus = hasApproval
    ? 'needs_review'
    : (payload.status === 'ready'
      ? 'prepared'
      : (payload.status === 'changed' ? 'changed' : 'needs_input'));
  const preparationNote = preparationStatus === 'prepared'
    ? t('preparationReadyNote')
    : (preparationStatus === 'changed'
      ? t('preparationChangedNote')
      : (preparationStatus === 'needs_review' ? t('preparationReviewNote') : t('preparationNeedsInputNote')));
  renderStatus(preparationStatus);
  clearComputeConfirmPanel();
  renderStats({ retry_count: 0, max_retries: 0, attempts: [] });
  const summaryRows = [];
  const appendRow = (label, value) => {
    if (value === null || typeof value === 'undefined') {
      return;
    }
    const text = Array.isArray(value) ? value.join(', ') : String(value);
    if (!text.trim()) {
      return;
    }
    summaryRows.push([label, text]);
  };
  if (payload.structured_request && payload.structured_request.request_summary) {
    appendRow(t('summaryRequestLabel'), payload.structured_request.request_summary);
  }
  if (payload.applied_defaults && payload.applied_defaults.length) {
    appendRow(t('summaryDefaultsLabel'), payload.applied_defaults.map((item) => formatDefaultEntry(item)).join('; '));
  }
  if (payload.generated_fields && payload.generated_fields.length) {
    appendRow(t('summaryGeneratedLabel'), payload.generated_fields.join(', '));
  }
  if (payload.precision_note) {
    appendRow(t('summaryPrecisionLabel'), payload.precision_note);
  }
  if (payload.approval && payload.approval.type === 'structure') {
    appendRow(t('summaryApprovalPending'), 'Pending');
  }
  if (payload.clarification_questions && payload.clarification_questions.length) {
    appendRow(t('summaryNeedsInput'), 'Pending');
  }
  renderTableWithNotes('summary', [t('summaryItemLabel'), t('summaryValueLabel')], summaryRows, [preparationNote], t('notExecutedYet'), 'compact');
  setPre('structured-results', JSON.stringify(payload.structured_request || {}, null, 2));
  setPre('input-preview', '');
  renderList('defaults-and-retries', [], t('noDefaultsOrRetries'));
  renderList('diagnostics', [
    ...(payload.missing_fields || []).map((field) => `${t('diagnosticMissingField')}: ${field}`),
    ...(payload.clarification_questions || []),
  ], t('noDiagnostics'));
  renderList('attempts', [], t('notExecutedYet'));
  setPre('raw-scf-output', '');
  setPre('raw-stdout', '');
  setPre('stderr-and-analysis', '');
  setPre('llm-result-analysis', llmResultAnalysisAvailable() ? t('llmResultAnalysisEmpty') : t('llmResultAnalysisUnavailable'));
  if (preparationStatus === 'changed') {
    clearApprovalPanel();
  } else {
    renderApprovalPanel(
      payload.approval && payload.approval.type === 'structure'
        ? payload.approval
        : buildTaskApprovalFromResult(payload)
    );
  }
  setAnalyzeState(false);
}
